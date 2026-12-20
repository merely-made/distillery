#[test]
fn shared_qualification_snapshots_match_the_supplier_assets() {
    assert_eq!(
        esp_test_support::SMOLLM2_INSTRUCT_V1,
        include_bytes!("../templates/smollm2-instruct-v1.json")
    );
    assert_eq!(
        esp_test_support::QWEN2_MOE_CONFIG_JSON,
        include_str!("support/architectures/qwen2_moe/config.json")
    );
    assert_eq!(
        esp_test_support::QWEN2_MOE_WEIGHTS,
        include_bytes!("support/architectures/qwen2_moe/model.safetensors")
    );
}
