use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use mesh::{
    BlobRef, BlobSink, BlobSource, Digest, DigestAlg, NamespaceError, namespace::BoxFuture,
};
use transport::{BlobError, BlobHash, BlobStore, IrohTransport, PeerID};

use crate::mesh_host::delivery::{DeliverySettings, FetchReport};

#[derive(Debug, thiserror::Error)]
pub enum CourierError {
    #[error("blob reference does not carry a 32-byte digest")]
    MalformedDigest,
    #[error("blob store: {0}")]
    Store(String),
}

pub trait BlobCourier: Send + Sync {
    fn fetch<'a>(
        &'a self,
        blob: &'a BlobRef,
        from: &'a [[u8; 32]],
    ) -> BoxFuture<'a, Result<bool, CourierError>>;

    fn holds<'a>(&'a self, _blob: &'a BlobRef) -> BoxFuture<'a, bool> {
        Box::pin(async { false })
    }

    fn fetch_reported<'a>(
        &'a self,
        blob: &'a BlobRef,
        from: &'a [[u8; 32]],
    ) -> BoxFuture<'a, Result<FetchReport, CourierError>> {
        Box::pin(async move {
            let served = self.fetch(blob, from).await?;
            Ok(FetchReport {
                served_by: None,
                attempts: u32::from(served),
                last_error: None,
            })
        })
    }
}

pub struct NoCourier;

impl BlobCourier for NoCourier {
    fn fetch<'a>(
        &'a self,
        _blob: &'a BlobRef,
        _from: &'a [[u8; 32]],
    ) -> BoxFuture<'a, Result<bool, CourierError>> {
        Box::pin(async move { Ok(false) })
    }
}

fn blob_hash(blob: &BlobRef) -> Result<BlobHash, CourierError> {
    blob.digest
        .as_32()
        .map(BlobHash::from_bytes)
        .map_err(|_| CourierError::MalformedDigest)
}

fn mesh_blob_tag(mesh_id: [u8; 32], digest: [u8; 32]) -> Vec<u8> {
    let mut tag = Vec::with_capacity(82);
    tag.extend_from_slice(b"mere/mesh/blob/v1\0");
    tag.extend_from_slice(&mesh_id);
    tag.extend_from_slice(&digest);
    tag
}

#[derive(Clone)]
pub struct TransportBlobSpace {
    blobs: Arc<BlobStore>,
    mesh_id: Option<[u8; 32]>,
}

impl TransportBlobSpace {
    pub fn new(blobs: Arc<BlobStore>) -> Self {
        Self {
            blobs,
            mesh_id: None,
        }
    }

    pub fn for_mesh(blobs: Arc<BlobStore>, mesh_id: [u8; 32]) -> Self {
        Self {
            blobs,
            mesh_id: Some(mesh_id),
        }
    }

    pub fn store(&self) -> &Arc<BlobStore> {
        &self.blobs
    }

    pub async fn put(&self, bytes: &[u8]) -> Result<BlobRef, NamespaceError> {
        let blob = BlobRef::blake3(bytes);
        let result = match self.tag(&blob) {
            Some(tag) => self.blobs.put_bytes_named(bytes.to_vec(), tag).await,
            None => self.blobs.put_bytes(bytes.to_vec()).await,
        };
        result.map_err(|err| NamespaceError::Backend(err.to_string()))?;
        Ok(blob)
    }

    pub async fn has(&self, blob: &BlobRef) -> bool {
        let Ok(hash) = blob_hash(blob) else {
            return false;
        };
        self.blobs.has(hash).await.unwrap_or(false)
    }

    pub async fn put_path(&self, path: &Path) -> Result<BlobRef, NamespaceError> {
        let backend = |err: String| NamespaceError::Backend(err);
        let byte_len = std::fs::metadata(path)
            .map_err(|err| backend(format!("{}: {err}", path.display())))?
            .len();
        let add = self.blobs.store().blobs().add_path(path);
        let hash = if self.mesh_id.is_some() {
            let held = add
                .temp_tag()
                .await
                .map_err(|err| backend(format!("import {}: {err:?}", path.display())))?;
            let hash = BlobHash::from(held.hash());
            let blob = Self::ref_of(hash, byte_len);
            if let Some(tag) = self.tag(&blob) {
                self.blobs
                    .pin(tag, hash)
                    .await
                    .map_err(|err| backend(err.to_string()))?;
            }
            hash
        } else {
            let found = add
                .with_tag()
                .await
                .map_err(|err| backend(format!("import {}: {err:?}", path.display())))?;
            BlobHash::from(found.hash)
        };
        Ok(Self::ref_of(hash, byte_len))
    }

    fn ref_of(hash: BlobHash, byte_len: u64) -> BlobRef {
        BlobRef {
            digest: Digest {
                alg: DigestAlg::Blake3,
                bytes: hash.to_bytes().to_vec(),
            },
            byte_len,
        }
    }

    pub async fn export_path(&self, blob: &BlobRef, path: &Path) -> Result<(), NamespaceError> {
        let hash = blob_hash(blob).map_err(|err| NamespaceError::Backend(err.to_string()))?;
        self.blobs
            .store()
            .blobs()
            .export(hash, path)
            .await
            .map(|_| ())
            .map_err(|err| NamespaceError::Backend(format!("export: {err:?}")))
    }

    pub async fn read_range(
        &self,
        blob: &BlobRef,
        offset: u64,
        length: usize,
    ) -> Result<(Vec<u8>, u64), NamespaceError> {
        let hash = blob_hash(blob).map_err(|err| NamespaceError::Backend(err.to_string()))?;
        let (bytes, total) = self
            .blobs
            .read_range(hash, offset, length)
            .await
            .map_err(|err| NamespaceError::Backend(err.to_string()))?;
        Ok((bytes.to_vec(), total))
    }

    pub async fn release(&self, blobs: &[BlobRef]) -> Result<u64, NamespaceError> {
        if self.mesh_id.is_none() {
            return Err(NamespaceError::Backend(
                "an unscoped transport blob space cannot release custody".into(),
            ));
        }
        let mut unique = HashSet::new();
        let mut released = 0;
        for blob in blobs {
            if !unique.insert(blob.clone()) {
                continue;
            }
            let Some(tag) = self.tag(blob) else {
                continue;
            };
            if self
                .blobs
                .release(tag)
                .await
                .map_err(|err| NamespaceError::Backend(err.to_string()))?
            {
                released += 1;
            }
        }
        Ok(released)
    }

    fn tag(&self, blob: &BlobRef) -> Option<Vec<u8>> {
        let mesh_id = self.mesh_id?;
        let digest = blob.digest.as_32().ok()?;
        Some(mesh_blob_tag(mesh_id, digest))
    }
}

impl BlobSource for TransportBlobSpace {
    fn fetch<'a>(
        &'a self,
        blob: &'a BlobRef,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, NamespaceError>> {
        Box::pin(async move {
            let Ok(hash) = blob_hash(blob) else {
                return Ok(None);
            };
            match self.blobs.get_bytes(hash).await {
                Ok(bytes) => Ok(Some(bytes.to_vec())),
                Err(BlobError::NotFound(_)) => Ok(None),
                Err(err) => Err(NamespaceError::Backend(err.to_string())),
            }
        })
    }
}

impl BlobSink for TransportBlobSpace {
    fn commit<'a>(&'a self, bytes: &'a [u8]) -> BoxFuture<'a, Result<BlobRef, NamespaceError>> {
        Box::pin(self.put(bytes))
    }
}

pub struct TransportCourier {
    transport: Arc<IrohTransport>,
    blobs: Arc<BlobStore>,
    mesh_id: Option<[u8; 32]>,
    settings: DeliverySettings,
}

impl TransportCourier {
    pub fn new(transport: Arc<IrohTransport>, blobs: Arc<BlobStore>) -> Self {
        Self {
            transport,
            blobs,
            mesh_id: None,
            settings: DeliverySettings::default(),
        }
    }

    pub fn for_mesh(
        transport: Arc<IrohTransport>,
        blobs: Arc<BlobStore>,
        mesh_id: [u8; 32],
    ) -> Self {
        Self {
            transport,
            blobs,
            mesh_id: Some(mesh_id),
            settings: DeliverySettings::default(),
        }
    }

    pub fn with_settings(mut self, settings: DeliverySettings) -> Self {
        self.settings = settings;
        self
    }

    async fn fetch_once(&self, peer: PeerID, hash: BlobHash) -> Result<(), BlobError> {
        match self.mesh_id {
            Some(mesh_id) => {
                let tag = mesh_blob_tag(mesh_id, hash.to_bytes());
                self.blobs
                    .fetch_from_named(&self.transport, peer, hash, tag)
                    .await
            },
            None => self.blobs.fetch_from(&self.transport, peer, hash).await,
        }
    }
}

impl BlobCourier for TransportCourier {
    fn fetch<'a>(
        &'a self,
        blob: &'a BlobRef,
        from: &'a [[u8; 32]],
    ) -> BoxFuture<'a, Result<bool, CourierError>> {
        Box::pin(async move { Ok(self.fetch_reported(blob, from).await?.served_by.is_some()) })
    }

    fn holds<'a>(&'a self, blob: &'a BlobRef) -> BoxFuture<'a, bool> {
        Box::pin(async move {
            match blob_hash(blob) {
                Ok(hash) => self.blobs.has(hash).await.unwrap_or(false),
                Err(_) => false,
            }
        })
    }

    fn fetch_reported<'a>(
        &'a self,
        blob: &'a BlobRef,
        from: &'a [[u8; 32]],
    ) -> BoxFuture<'a, Result<FetchReport, CourierError>> {
        Box::pin(async move {
            let hash = blob_hash(blob)?;
            let mut report = FetchReport::default();
            for carrier in from {
                let Ok(peer) = PeerID::from_bytes(carrier) else {
                    continue;
                };
                for attempt in 0..=self.settings.retries {
                    if attempt > 0 {
                        tokio::time::sleep(self.settings.retry_wait).await;
                    }
                    report.attempts += 1;
                    match tokio::time::timeout(self.settings.timeout, self.fetch_once(peer, hash))
                        .await
                    {
                        Ok(Ok(())) => {
                            report.served_by = Some(*carrier);
                            return Ok(report);
                        },
                        Ok(Err(err)) => report.last_error = Some(err.to_string()),
                        Err(_) => {
                            report.last_error =
                                Some(format!("no finish within {:?}", self.settings.timeout));
                        },
                    }
                }
            }
            Ok(report)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn the_transport_store_addresses_blobs_the_way_the_mesh_does() {
        let space = TransportBlobSpace::new(Arc::new(BlobStore::new()));
        let bytes = b"a job's input";
        let blob = space.put(bytes).await.unwrap();
        assert_eq!(blob, BlobRef::blake3(bytes));
        assert!(space.has(&blob).await);
        assert_eq!(space.fetch(&blob).await.unwrap(), Some(bytes.to_vec()));
    }

    #[tokio::test]
    async fn an_absent_blob_reads_as_absent_rather_than_erroring() {
        let space = TransportBlobSpace::new(Arc::new(BlobStore::new()));
        let never = BlobRef::blake3(b"never stored");
        assert!(!space.has(&never).await);
        assert_eq!(space.fetch(&never).await.unwrap(), None);
    }

    #[tokio::test]
    async fn a_host_with_no_lane_says_nobody_served_it() {
        let served = NoCourier
            .fetch(&BlobRef::blake3(b"x"), &[[1; 32]])
            .await
            .unwrap();
        assert!(!served, "not an error — a fact about the ring");
    }

    #[tokio::test]
    async fn a_mesh_releases_only_its_own_custody_tag() {
        const MESH: [u8; 32] = [0x4d; 32];
        let store = Arc::new(BlobStore::new_collecting(Duration::from_millis(10)));
        let space = TransportBlobSpace::for_mesh(store.clone(), MESH);
        let bytes = b"shared content";
        let blob = space.put(bytes).await.unwrap();
        store
            .put_bytes_named(bytes.to_vec(), b"eidetic/shared")
            .await
            .unwrap();

        assert_eq!(space.release(std::slice::from_ref(&blob)).await.unwrap(), 1);
        assert_eq!(space.release(std::slice::from_ref(&blob)).await.unwrap(), 0);
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert!(
            space.has(&blob).await,
            "eidetic's independent tag keeps the shared bytes present"
        );
    }
}
