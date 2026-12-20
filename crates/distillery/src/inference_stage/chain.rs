use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use esp::infer::InferError;
use esp::infer::decoder::WeightFormat;
use esp::infer::decoder::stage::{
    HIDDEN, SCORES, StageExecutor, StageHidden, WireCall, decode_hidden, encode_hidden,
};
use serde::Serialize;
use transport::{Alpn, IrohTransport, PeerID, Transport};

use super::{
    CONTROL_BYTES, STAGE_ALPN, StageCall, StageOperation, StageRequest, StageSettings, discovery,
};

pub(super) async fn read_reply(
    stream: &mut (impl tokio::io::AsyncRead + Unpin),
    limit: usize,
) -> Result<Vec<u8>, String> {
    use tokio::io::AsyncReadExt;
    let reply = notochord::read_frame(stream, limit as u32)
        .await
        .map_err(|e| e.to_string())?;
    match stream.read(&mut [0u8; 1]).await {
        Ok(0) => Ok(reply),
        Ok(_) => Err("stage reply carried bytes past its frame".into()),
        Err(e) => Err(e.to_string()),
    }
}

#[derive(Clone)]
pub struct StagePeer {
    pub peer: PeerID,
    pub credential: Vec<u8>,
    pub request: StageRequest,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct StageTraffic {
    pub forwards: u64,
    pub payload_bytes_sent: u64,
    pub payload_bytes_received: u64,
    pub elapsed_seconds: f64,
    pub restarts: Vec<esp::infer::provider::ExecutionPlacement>,
}

pub(super) fn peer_label(peer: &StagePeer) -> String {
    let id: String = peer.peer.to_bytes().iter().map(|b| format!("{b:02x}")).collect();
    format!("{id} layers {}..{}", peer.request.range.first, peer.request.range.end)
}

#[derive(Clone, Copy, Debug)]
pub struct StageShape {
    pub hidden: usize,
    pub vocab: usize,
    pub context: usize,
    pub layers: usize,
}

pub struct StageChain {
    transport: Arc<IrohTransport>,
    pub(super) runtime: tokio::runtime::Handle,
    pub(super) peers: Vec<StagePeer>,
    pub(super) settings: StageSettings,
    format: WeightFormat,
    pub(super) width: usize,
    vocab: usize,
    pub(super) max_seq: usize,
    pub(super) traffic: Arc<Mutex<StageTraffic>>,
    peers_permitted: Arc<dyn Fn(PeerID) -> bool + Send + Sync>,
    cleanup_timeout: Duration,
    pub(super) finished: AtomicBool,
}
impl std::fmt::Debug for StageChain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StageChain")
            .field("stages", &self.peers.len())
            .finish()
    }
}
impl StageChain {
    pub fn new(
        transport: Arc<IrohTransport>,
        runtime: tokio::runtime::Handle,
        peers: Vec<StagePeer>,
        settings: StageSettings,
        format: WeightFormat,
        shape: StageShape,
        peers_permitted: Arc<dyn Fn(PeerID) -> bool + Send + Sync>,
    ) -> Result<Self, String> {
        settings.validate()?;
        let StageShape {
            hidden: width,
            vocab,
            context: max_seq,
            layers,
        } = shape;
        if peers.len() < 2 || width == 0 || max_seq == 0 || vocab == 0 {
            return Err("stage chain needs two devices and valid hidden dimensions".into());
        }
        let session = &peers[0].request.session;
        let mut end = 0;
        for (i, peer) in peers.iter().enumerate() {
            peer.request
                .range
                .validate(layers)
                .map_err(|e| e.to_string())?;
            if peer.request.range.first != end
                || peer.request.session != *session
                || peer.request.row != peers[0].request.row
                || peer.request.loader != peers[0].request.loader
                || peers[..i].iter().any(|p| p.peer == peer.peer)
            {
                return Err("stage chain gap, overlap, repeated device or session mismatch".into());
            }
            end = peer.request.range.end;
        }
        if end != layers {
            return Err("stage chain does not cover all layers".into());
        }
        Ok(Self {
            transport,
            runtime,
            peers,
            cleanup_timeout: settings.call_timeout,
            settings,
            format,
            width,
            vocab,
            max_seq,
            traffic: Arc::new(Mutex::new(StageTraffic::default())),
            finished: AtomicBool::new(false),
            peers_permitted,
        })
    }
    pub fn traffic(&self) -> Arc<Mutex<StageTraffic>> {
        self.traffic.clone()
    }

    pub fn with_cleanup_timeout(mut self, timeout: Duration) -> Result<Self, String> {
        if timeout.is_zero() {
            return Err("stage cleanup timeout must be positive".into());
        }
        self.cleanup_timeout = timeout;
        Ok(self)
    }
    pub fn placement_description(&self) -> String {
        let workers = self
            .peers
            .iter()
            .map(peer_label)
            .collect::<Vec<_>>()
            .join("; ");
        format!("layer stages: {workers}")
    }
    pub(super) async fn call(
        &self,
        peer: &StagePeer,
        wire: WireCall,
        to: usize,
        hidden: &[u8],
        operation: StageOperation,
    ) -> Result<Vec<u8>, String> {
        tokio::time::timeout(self.settings.call_timeout, async {
            if !(self.peers_permitted)(peer.peer) {
                return Err("stage peer no longer has personal graph read authority".into());
            }
            let mut stream = self
                .transport
                .connect(peer.peer, Alpn::new(STAGE_ALPN))
                .await
                .map_err(|e| e.to_string())?;
            let call = serde_json::to_vec(&StageCall {
                credential: peer.credential.clone(),
                request: peer.request.clone(),
                start: wire.start,
                run: wire.run,
                capture: wire.capture,
                to,
                operation,
            })
            .map_err(|e| e.to_string())?;
            notochord::write_frame(&mut stream, &call, CONTROL_BYTES as u32)
                .await
                .map_err(|e| e.to_string())?;
            if !(self.peers_permitted)(peer.peer) {
                return Err("stage peer read authority changed".into());
            }
            if operation == StageOperation::Forward {
                notochord::write_frame(&mut stream, hidden, self.settings.max_hidden_bytes as u32)
                    .await
                    .map_err(|e| e.to_string())?;
            }
            let limit = if operation == StageOperation::Forward {
                self.settings.max_hidden_bytes
            } else {
                CONTROL_BYTES
            };
            read_reply(&mut stream, limit).await
        })
        .await
        .map_err(|_| "stage call timed out".to_string())?
    }
    pub fn wait_ready(&self) -> Result<(), InferError> {
        self.runtime
            .block_on(async {
                tokio::time::timeout(self.settings.call_timeout, async {
                    loop {
                        let mut ready = true;
                        for peer in &self.peers {
                            if !(self.peers_permitted)(peer.peer) {
                                return Err(
                                    "stage peer no longer has graph read authority".to_string()
                                );
                            }
                            match self
                                .call(peer, WireCall::default(), 0, &[], StageOperation::Probe)
                                .await
                            {
                                Ok(reply) if reply == b"ready" => {},
                                _ => ready = false,
                            }
                        }
                        if ready {
                            return Ok(());
                        }
                        tokio::time::sleep(Duration::from_millis(25)).await;
                    }
                })
                .await
                .map_err(|_| "stage preparation deadline expired".to_string())?
            })
            .map_err(InferError::StageUnavailable)
    }
    pub fn finish(&self) {
        if self.finished.swap(true, Ordering::SeqCst) {
            return;
        }
        self.runtime.block_on(async {
            let _ = tokio::time::timeout(self.cleanup_timeout, async {
                for peer in &self.peers {
                    let _ = self
                        .call(peer, WireCall::default(), 0, &[], StageOperation::Finish)
                        .await;
                    let _ = discovery::query(
                        &self.transport,
                        peer.peer,
                        peer.request.clone(),
                        StageOperation::ReleaseReservation,
                        self.cleanup_timeout,
                    )
                    .await;
                }
            })
            .await;
        });
    }
}
impl StageExecutor for StageChain {
    fn returns_logits(&self) -> bool {
        true
    }
    fn session_id(&self) -> Option<&str> {
        Some(&self.peers[0].request.session)
    }
    fn forward(&self, hidden: StageHidden, start: usize) -> Result<StageHidden, InferError> {
        if self.finished.load(Ordering::SeqCst) {
            return Err(InferError::StageUnavailable(
                "stage placement retired".into(),
            ));
        }
        let [batch, seq, width] = hidden.dims();
        if batch != 1
            || width != self.width
            || hidden.dtype() != self.format.activation_dtype()
            || start.checked_add(seq).is_none_or(|end| end > self.max_seq)
        {
            return Err(InferError::InvalidRequest(
                "stage chain hidden dimensions, dtype or context".into(),
            ));
        }
        let device = hidden.device();
        let now = std::time::Instant::now();
        let mut bytes = zeroize::Zeroizing::new(
            encode_hidden(HIDDEN, hidden, self.settings.max_hidden_bytes).map_err(|e| {
                InferError::StageUnavailable(format!("stage prefill is unavailable: {e}"))
            })?,
        );
        for peer in &self.peers {
            let sent = bytes.len() as u64;
            bytes = zeroize::Zeroizing::new(
                self.runtime
                    .block_on(self.call(
                        peer,
                        WireCall {
                            start,
                            ..WireCall::default()
                        },
                        0,
                        &bytes,
                        StageOperation::Forward,
                    ))
                    .map_err(|e| InferError::StageUnavailable(e))?,
            );
            let mut traffic = self.traffic.lock().unwrap();
            traffic.payload_bytes_sent += sent;
            traffic.payload_bytes_received += bytes.len() as u64;
        }
        let result = decode_hidden(&bytes, SCORES, self.vocab, 1, WeightFormat::F32, &device)?;
        let mut traffic = self.traffic.lock().unwrap();
        traffic.forwards += 1;
        traffic.elapsed_seconds += now.elapsed().as_secs_f64();
        Ok(result)
    }
}

