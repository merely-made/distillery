use std::sync::{Arc, PoisonError, RwLock};

use muniment::Backend;
use murm_sync::{Offered, Presented};

use crate::mesh_custody::{CustodyError, MeshCustody, MeshDocuments};
use crate::mesh_host::MeshHost;

#[derive(Debug, thiserror::Error)]
pub(crate) enum PresentError {
    #[error(transparent)]
    Custody(#[from] CustodyError),
    #[error("{0}")]
    Host(String),
}

#[derive(Clone, Debug, Default)]
pub(crate) struct OfferCell(Arc<RwLock<Option<MeshDocuments>>>);

impl OfferCell {
    pub(crate) fn hold(&self, documents: &MeshDocuments) {
        let mut held = self.0.write().unwrap_or_else(PoisonError::into_inner);
        if held.as_ref() != Some(documents) {
            *held = Some(documents.clone());
        }
    }

    pub(crate) fn offered(&self) -> Offered {
        match &*self.0.read().unwrap_or_else(PoisonError::into_inner) {
            Some(documents) => Offered::Documents(Presented {
                persona: documents.persona.clone(),
                device: documents.device.clone(),
            }),
            None => Offered::Proof(Vec::new()),
        }
    }
}

pub(crate) struct Presence {
    custody: Arc<dyn MeshCustody>,
    last: Option<MeshDocuments>,
    offer: OfferCell,
}

impl Presence {
    pub(crate) fn new(custody: Arc<dyn MeshCustody>, offer: OfferCell) -> Self {
        Self {
            custody,
            last: None,
            offer,
        }
    }

    pub(crate) async fn refresh<B>(&mut self, host: &MeshHost<B>) -> Result<bool, PresentError>
    where
        B: Backend + Clone + Send + Sync + 'static,
    {
        let custody = self.custody.clone();
        let documents = tokio::task::spawn_blocking(move || custody.documents())
            .await
            .map_err(|error| PresentError::Host(error.to_string()))??;
        self.offer.hold(&documents);
        if self.last.as_ref() == Some(&documents) {
            return Ok(false);
        }
        host.present(documents.persona.clone(), documents.device.clone())
            .await
            .map_err(|error| PresentError::Host(error.to_string()))?;
        self.last = Some(documents);
        Ok(true)
    }
}
