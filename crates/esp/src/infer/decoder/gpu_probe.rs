use burn::tensor::DeviceKind;

use crate::infer::provider::InferError;

pub use burn::tensor::DeviceKind as DecoderGpuKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum GpuDeviceType {
    Discrete,
    Integrated,
    Virtual,
    Cpu,
    Other,
}

impl std::fmt::Display for GpuDeviceType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let word = match self {
            GpuDeviceType::Discrete => "discrete",
            GpuDeviceType::Integrated => "integrated",
            GpuDeviceType::Virtual => "virtual",
            GpuDeviceType::Cpu => "cpu",
            GpuDeviceType::Other => "other",
        };
        f.write_str(word)
    }
}

#[cfg(not(target_family = "wasm"))]
impl From<wgpu::DeviceType> for GpuDeviceType {
    fn from(value: wgpu::DeviceType) -> Self {
        match value {
            wgpu::DeviceType::DiscreteGpu => GpuDeviceType::Discrete,
            wgpu::DeviceType::IntegratedGpu => GpuDeviceType::Integrated,
            wgpu::DeviceType::VirtualGpu => GpuDeviceType::Virtual,
            wgpu::DeviceType::Cpu => GpuDeviceType::Cpu,
            wgpu::DeviceType::Other => GpuDeviceType::Other,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GpuAdapterFacts {
    pub name: String,
    pub backend: String,
    pub device_type: GpuDeviceType,
    pub matched_requested_class: bool,
}

impl std::fmt::Display for GpuAdapterFacts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} ({}, {} adapter)",
            self.name, self.backend, self.device_type
        )
    }
}

#[cfg(not(target_family = "wasm"))]
fn auto_backend() -> wgpu::Backend {
    if cfg!(target_os = "macos") {
        wgpu::Backend::Metal
    } else {
        wgpu::Backend::Vulkan
    }
}

#[cfg(not(target_family = "wasm"))]
fn device_override() -> Result<Option<DeviceKind>, InferError> {
    const VAR: &str = "CUBECL_WGPU_DEFAULT_DEVICE";

    let Ok(value) = std::env::var(VAR) else {
        return Ok(None);
    };
    let parsed = if let Some(inner) = value.strip_prefix("DiscreteGpu(") {
        inner
            .strip_suffix(')')
            .and_then(|index| index.parse().ok())
            .map(DeviceKind::DiscreteGpu)
    } else if let Some(inner) = value.strip_prefix("IntegratedGpu(") {
        inner
            .strip_suffix(')')
            .and_then(|index| index.parse().ok())
            .map(DeviceKind::IntegratedGpu)
    } else if let Some(inner) = value.strip_prefix("VirtualGpu(") {
        inner
            .strip_suffix(')')
            .and_then(|index| index.parse().ok())
            .map(DeviceKind::VirtualGpu)
    } else if value == "Cpu" {
        Some(DeviceKind::Cpu)
    } else {
        None
    };

    parsed.map(Some).ok_or_else(|| {
        InferError::Backend(format!(
            "{VAR} is set to {value:?}, which the wgpu runtime cannot parse and would \
             silently ignore. Set it to DiscreteGpu(n), IntegratedGpu(n), VirtualGpu(n) \
             or Cpu, or unset it."
        ))
    })
}

#[cfg(not(target_family = "wasm"))]
pub fn probe_gpu_adapter(kind: DecoderGpuKind) -> Result<GpuAdapterFacts, InferError> {
    let backend = auto_backend();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: backend.into(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });

    let requested = match kind {
        DeviceKind::DefaultDevice => device_override()?.unwrap_or(DeviceKind::DefaultDevice),
        other => other,
    };

    let (wanted, index) = match requested {
        DeviceKind::DiscreteGpu(index) => (wgpu::DeviceType::DiscreteGpu, index),
        DeviceKind::IntegratedGpu(index) => (wgpu::DeviceType::IntegratedGpu, index),
        DeviceKind::VirtualGpu(index) => (wgpu::DeviceType::VirtualGpu, index),
        DeviceKind::Cpu => (wgpu::DeviceType::Cpu, 0),
        DeviceKind::DefaultDevice => return best_available(&instance, backend),
        DeviceKind::Existing(id) => {
            return Err(InferError::Backend(format!(
                "an existing wgpu setup (device {id}) is supplied by its creator, so no \
                 adapter selection happens that this probe could report"
            )));
        },
    };

    let adapters = pollster::block_on(instance.enumerate_adapters(backend.into()));
    let mut matching = Vec::new();
    let mut unclassified = Vec::new();
    for adapter in adapters {
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Other {
            unclassified.push(info);
        } else if info.device_type == wanted {
            matching.push(info);
        }
    }

    if index < matching.len() {
        return Ok(facts(matching.swap_remove(index), true));
    }
    if index < unclassified.len() {
        return Ok(facts(unclassified.swap_remove(index), false));
    }
    Err(InferError::Backend(format!(
        "no {wanted:?} adapter at index {index} on the {backend} backend: {} of that class \
         and {} unclassified adapter(s) are present",
        matching.len(),
        unclassified.len()
    )))
}

#[cfg(not(target_family = "wasm"))]
fn best_available(
    instance: &wgpu::Instance,
    backend: wgpu::Backend,
) -> Result<GpuAdapterFacts, InferError> {
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        ..wgpu::RequestAdapterOptions::default()
    }))
    .map_err(|error| {
        InferError::Backend(format!(
            "no adapter available on the {backend} backend for a best-available \
             request: {error}"
        ))
    })?;
    Ok(facts(adapter.get_info(), true))
}

#[cfg(not(target_family = "wasm"))]
fn facts(info: wgpu::AdapterInfo, matched_requested_class: bool) -> GpuAdapterFacts {
    GpuAdapterFacts {
        name: info.name,
        backend: info.backend.to_string(),
        device_type: info.device_type.into(),
        matched_requested_class,
    }
}

#[cfg(not(target_family = "wasm"))]
pub fn best_gpu() -> Result<(DecoderGpuKind, GpuAdapterFacts), InferError> {
    let confirmed = |kind: DecoderGpuKind, class: GpuDeviceType| {
        let facts = probe_gpu_adapter(kind.clone())?;
        if facts.device_type == class && facts.matched_requested_class {
            Ok((kind, facts))
        } else {
            Err(InferError::Backend(format!(
                "a {class} GPU was requested, but the runtime would bind {facts}"
            )))
        }
    };
    confirmed(DecoderGpuKind::DiscreteGpu(0), GpuDeviceType::Discrete).or_else(|discrete| {
        confirmed(DecoderGpuKind::IntegratedGpu(0), GpuDeviceType::Integrated)
            .map_err(|integrated| InferError::Backend(format!("{discrete}; {integrated}")))
    })
}

#[cfg(target_family = "wasm")]
pub fn best_gpu() -> Result<(DecoderGpuKind, GpuAdapterFacts), InferError> {
    probe_gpu_adapter(DecoderGpuKind::DefaultDevice).map(|facts| (DecoderGpuKind::DefaultDevice, facts))
}

#[cfg(target_family = "wasm")]
pub fn probe_gpu_adapter(_kind: DecoderGpuKind) -> Result<GpuAdapterFacts, InferError> {
    Err(InferError::Backend(
        "WebGPU exposes a single device and no adapter enumeration, so there is no \
         selection to report"
            .into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe_names_a_real(kind: DecoderGpuKind, class: GpuDeviceType) {
        let facts = match probe_gpu_adapter(kind.clone()) {
            Ok(facts) => facts,
            Err(refusal) => {
                println!("no {class} GPU here, skipped: {refusal}");
                return;
            },
        };
        println!("{kind:?}: {facts}");
        assert_eq!(
            facts.device_type, class,
            "an adapter reported as another class means cubecl substituted one: {facts:?}"
        );
        assert!(
            facts.matched_requested_class,
            "an answer that came out of the unclassified fallback list is the silent \
             substitution this probe exists to catch: {facts:?}"
        );
        assert!(!facts.name.trim().is_empty(), "{facts:?}");
        assert!(!facts.backend.trim().is_empty(), "{facts:?}");
    }

    #[test]
    fn the_discrete_probe_names_a_real_discrete_adapter() {
        probe_names_a_real(DecoderGpuKind::DiscreteGpu(0), GpuDeviceType::Discrete);
    }

    #[test]
    fn the_integrated_probe_names_a_real_integrated_adapter() {
        probe_names_a_real(DecoderGpuKind::IntegratedGpu(0), GpuDeviceType::Integrated);
    }

    #[test]
    fn the_best_gpu_is_a_confirmed_discrete_or_integrated_adapter() {
        let (kind, facts) = best_gpu().expect("this machine has a discrete or integrated GPU");
        println!("best: {kind:?}: {facts}");
        let class = match kind {
            DecoderGpuKind::DiscreteGpu(0) => GpuDeviceType::Discrete,
            DecoderGpuKind::IntegratedGpu(0) => GpuDeviceType::Integrated,
            other => panic!("best_gpu chose {other:?}"),
        };
        assert_eq!(facts.device_type, class, "{facts:?}");
        assert!(facts.matched_requested_class, "{facts:?}");
        if probe_gpu_adapter(DecoderGpuKind::DiscreteGpu(0))
            .is_ok_and(|discrete| discrete.device_type == GpuDeviceType::Discrete && discrete.matched_requested_class)
        {
            assert_eq!(class, GpuDeviceType::Discrete, "a confirmed discrete GPU comes first");
        }
    }

    #[test]
    fn an_absent_index_is_refused_rather_than_panicking_or_substituting() {
        let refusal = probe_gpu_adapter(DecoderGpuKind::DiscreteGpu(99))
            .expect_err("no machine has a hundred discrete GPUs");
        let message = refusal.to_string();
        println!("absent index refusal: {message}");
        assert!(message.contains("99"), "{message}");
    }
}
