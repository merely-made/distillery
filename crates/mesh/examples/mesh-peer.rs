use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use identity::{IdentityProvider, InMemoryProvider};
use mesh::{
    DevicePolicy, HostFacts, HostOffer, JobControl, JobState, MemoryBlobSpace, MeshEvent,
    MeshAuthor, MeshStore, ResourceRegistry, SyncedMesh, WorkerAction, next_action, registry::run_job,
    registry::run_legacy,
};
use muniment::Backend;
use murm_sync::IrohOverlay;
use p2panda_core::Hash;
use tokio::io::{AsyncBufReadExt, BufReader};
use transport::IrohTransport;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn hex8(bytes: &[u8]) -> String {
    bytes.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

fn env_hash(var: &str) -> Result<[u8; 32], String> {
    let value = std::env::var(var).map_err(|_| format!("set {var} (any string)"))?;
    Ok(*Hash::digest(value.as_bytes()).as_bytes())
}

enum Mode {
    Work,
    Post(String),
}

struct Args {
    mode: Mode,
    peer_tickets: Vec<String>,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let mode = match args.next().as_deref() {
        Some("work") => Mode::Work,
        Some("post") => {
            let text = args
                .next()
                .ok_or_else(|| "post needs the text to echo: mesh-peer post <text>".to_string())?;
            Mode::Post(text)
        },
        other => {
            return Err(format!(
                "usage: mesh-peer work|post <text> [--peer <ticket>] (got {other:?})"
            ));
        },
    };
    let mut peer_tickets = Vec::new();
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--peer" => peer_tickets.push(
                args.next()
                    .ok_or_else(|| "--peer needs a ticket".to_string())?,
            ),
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Args { mode, peer_tickets })
}

async fn connect_ticket(
    transport: &IrohOverlay,
    mesh_id: [u8; 32],
    ticket: &str,
) -> Result<(), String> {
    let peer = transport
        .add_peer_ticket(ticket.trim())
        .await
        .map_err(|e| format!("bad ticket: {e}"))?;
    transport
        .set_topics(peer, &[murm_sync::sync_overlay_topic(mesh_id)])
        .await
        .map_err(|e| format!("set topics: {e}"))?;
    println!("connected peer {}", hex8(&peer.to_bytes()));
    Ok(())
}

fn print_board(board: &mesh::JobBoard) {
    for job in board.jobs() {
        let state = match &job.state {
            JobState::Posted => "posted".to_string(),
            JobState::Claimed { winner } => format!("claimed by {}", hex8(winner)),
            JobState::Done { winner, result } => format!(
                "done by {} → {:?}",
                hex8(winner),
                String::from_utf8_lossy(result)
            ),
            JobState::Committed { winner, output } => format!(
                "committed by {} → {} ({} bytes)",
                hex8(winner),
                hex8(&output.blob.digest.bytes),
                output.blob.byte_len
            ),
        };
        let asked = match (&job.spec, job.kind) {
            (Some(spec), _) => spec.resource.to_string(),
            (None, Some(kind)) => format!("{kind:?}"),
            (None, None) => "?".to_string(),
        };
        println!("  job {} [{asked}] {state}", hex8(&job.id.0));
    }
}

#[tokio::main]
async fn main() -> Result<(), String> {
    let args = parse_args()?;
    let mesh_id = env_hash("MESH_SPACE")?;
    let seed = env_hash("MESH_SEED")?;

    let provider = InMemoryProvider::from_seed(seed);
    let author = MeshAuthor::in_process(
        &provider
            .derive_keypair(b"mesh-author")
            .map_err(|e| format!("derive author key: {e}"))?,
    );
    let me = author.public_key();

    let carrier = IrohTransport::builder(provider.master_keypair())
        .bind()
        .await
        .map_err(|e| format!("bind transport: {e}"))?;
    let transport = Arc::new(
        IrohOverlay::builder()
            .gossip()
            .mount(Arc::new(carrier))
            .await
            .map_err(|e| format!("mount overlay: {e}"))?,
    );
    let ticket = transport
        .ticket()
        .await
        .map_err(|e| format!("ticket: {e}"))?;
    let dialable = transport
        .endpoint_addr()
        .await
        .map_err(|e| format!("endpoint addr: {e}"))?
        .ip_addrs()
        .map(|a| a.to_string())
        .collect::<Vec<_>>()
        .join(", ");

    println!("mesh-peer — resource-coordination M1 rehearsal");
    println!("space  : {}", hex8(&mesh_id));
    println!("me     : {}", hex8(&me));
    println!("addrs  : {dialable}");
    println!("ticket : {ticket}");
    println!("paste a peer's ticket on stdin (or pass --peer) to connect.\n");

    for t in &args.peer_tickets {
        connect_ticket(&transport, mesh_id, t).await?;
    }

    let stdin_transport = Arc::clone(&transport);
    tokio::spawn(async move {
        let mut lines = BufReader::new(tokio::io::stdin()).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let line = line.trim().to_string();
            if line.is_empty() {
                continue;
            }
            if let Err(e) = connect_ticket(&stdin_transport, mesh_id, &line).await {
                eprintln!("{e}");
            }
        }
    });

    return match std::env::var("MESH_DB") {
        Ok(path) => {
            let store = MeshStore::at_path(&path).map_err(|e| format!("store: {e}"))?;
            run(store, transport, author, me, mesh_id, args.mode).await
        },
        Err(_) => {
            run(
                MeshStore::in_memory(),
                transport,
                author,
                me,
                mesh_id,
                args.mode,
            )
            .await
        },
    };
}

async fn run<B: Backend + Clone + Send + Sync + 'static>(
    store: MeshStore<B>,
    transport: Arc<IrohOverlay>,
    author: MeshAuthor,
    me: [u8; 32],
    mesh_id: [u8; 32],
    mode: Mode,
) -> Result<(), String> {
    let (endpoint, gossip) = transport
        .space_parts()
        .ok_or_else(|| "transport has no sync parts (gossip not enabled?)".to_string())?;
    let synced = SyncedMesh::join(&endpoint, &gossip, store, mesh_id)
        .await
        .map_err(|e| format!("join mesh: {e}"))?;

    match mode {
        Mode::Post(text) => {
            let posted = synced
                .author(
                    &author,
                    &MeshEvent::JobPosted {
                        kind: mesh::JobKind::Echo,
                        payload: text.into_bytes(),
                        nonce: now_ms(),
                        at_ms: now_ms(),
                    },
                )
                .await
                .map_err(|e| format!("post: {e}"))?;
            let id = mesh::JobId(*posted.hash.as_bytes());
            println!("posted job {} — waiting for a worker…", hex8(&id.0));

            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                let board = synced.board().await.map_err(|e| format!("board: {e}"))?;
                let status = synced.sync_status();
                println!(
                    "board ({} jobs; sync: {} rounds, {} ops received):",
                    board.len(),
                    status.sync_rounds,
                    status.ops_received
                );
                print_board(&board);
                if let Some(JobState::Done { winner, result }) =
                    board.job(id).map(|j| j.state.clone())
                {
                    println!(
                        "\nresult landed: {:?} (worked by {})",
                        String::from_utf8_lossy(&result),
                        hex8(&winner)
                    );
                    std::process::exit(0);
                }
            }
        },
        Mode::Work => {
            let registry = ResourceRegistry::builtin();
            let policy = DevicePolicy::unsupervised();
            let blobs = MemoryBlobSpace::in_memory();
            println!(
                "working — watching the board for unleased jobs (offering {})…",
                registry
                    .resources()
                    .map(|id| id.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let mut last_status = String::new();
            loop {
                tokio::time::sleep(Duration::from_millis(500)).await;
                let board = synced.board().await.map_err(|e| format!("board: {e}"))?;
                let offer = HostOffer::new(&registry, HostFacts::cpu(1024), &policy).at(now_ms());
                match next_action(&board, &me, &offer) {
                    action @ (WorkerAction::Grant { .. }
                    | WorkerAction::Heartbeat { .. }
                    | WorkerAction::Reclaim { .. }) => {
                        return Err(format!(
                            "mesh-peer does not supervise leases; {action:?} needs a host \
                             supervisor (mesh host lanes plan, gate H0)"
                        ));
                    },
                    WorkerAction::Claim(id) => {
                        println!("claiming job {}", hex8(&id.0));
                        synced
                            .author(
                                &author,
                                &MeshEvent::JobClaimed {
                                    job: id.0,
                                    at_ms: now_ms(),
                                },
                            )
                            .await
                            .map_err(|e| format!("claim: {e}"))?;
                    },
                    WorkerAction::Execute(id) => {
                        let job = board.job(id).expect("execute targets a known job");
                        let (_cancel, control) = JobControl::new();
                        let event = match &job.spec {
                            Some(spec) => {
                                let output = run_job(&registry, spec, &blobs, &blobs, &control)
                                    .await
                                    .map_err(|e| format!("run {}: {e}", spec.resource))?;
                                println!(
                                    "executed job {} [{}] → {} ({} bytes)",
                                    hex8(&id.0),
                                    spec.resource,
                                    hex8(&output.blob.digest.bytes),
                                    output.blob.byte_len
                                );
                                MeshEvent::JobDoneV2 {
                                    job: id.0,
                                    output: Box::new(output),
                                    at_ms: now_ms(),
                                }
                            },
                            None => {
                                let payload = job
                                    .payload
                                    .as_deref()
                                    .expect("execute targets a job whose input is retained");
                                let kind = job.kind.expect("an M1 job carries its kind");
                                let result = run_legacy(&registry, kind, payload, &control)
                                    .await
                                    .map_err(|e| format!("run {kind:?}: {e}"))?;
                                println!(
                                    "executed job {} [{kind:?}] → {:?}",
                                    hex8(&id.0),
                                    String::from_utf8_lossy(&result)
                                );
                                MeshEvent::JobDone {
                                    job: id.0,
                                    result,
                                    at_ms: now_ms(),
                                }
                            },
                        };
                        synced
                            .author(&author, &event)
                            .await
                            .map_err(|e| format!("return result: {e}"))?;
                    },
                    WorkerAction::Idle => {
                        let status = synced.sync_status();
                        let line = format!(
                            "idle — board {} jobs; sync {} rounds, {} ops received",
                            board.len(),
                            status.sync_rounds,
                            status.ops_received
                        );
                        if line != last_status {
                            println!("{line}");
                            print_board(&board);
                            last_status = line;
                        }
                    },
                }
            }
        },
    }
}
