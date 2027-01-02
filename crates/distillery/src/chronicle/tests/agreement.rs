use super::*;

#[test]
fn a_shared_observation_serves_each_peers_own_snapshot_and_resume_version() {
    let mut endpoint = endpoint();
    let session = endpoint.request().session;
    let cursor = |revision| ResumeRequest::new(session.clone(), SceneEpoch(7), Revision(revision));
    endpoint
        .observe(
            &board(),
            &[
                ResidentReceipt::MaintenanceIdle,
                ResidentReceipt::StopRequested,
                ResidentReceipt::MaintenanceIdle,
            ],
            ChronicleRevision::new(42, 7, 12),
        )
        .unwrap();

    for minor in [3, 0, 2, 1, 3] {
        let version = ProtocolVersion { major: 1, minor };
        let request = ProjectionRequest {
            version,
            ..endpoint.request()
        };
        let snapshot = endpoint.snapshot(request).unwrap();
        assert_eq!(snapshot.version, version);
        let replay = endpoint.resume_at(cursor(11), version).unwrap();
        assert!(replay.agrees(version, &session));
        let ResumeReply::Diffs(diffs) = replay else {
            panic!("lost a contiguous Chronicle update");
        };
        assert_eq!(diffs.len(), 1);
        assert_eq!(diffs[0].scene.base, Revision(11));
        assert_eq!(diffs[0].scene.revision, Revision(12));
        let ResumeReply::Snapshot(fresh) = endpoint.resume_at(cursor(1), version).unwrap() else {
            panic!("expected a fresh keyframe outside retained history");
        };
        assert_eq!(*fresh, snapshot);
        assert!(matches!(
            endpoint.resume_at(cursor(12), version),
            Ok(ResumeReply::Current(_))
        ));
    }
    assert_eq!(endpoint.request().version, ProtocolVersion::V1);
}

#[test]
fn unsupported_versions_cannot_read_even_a_current_cursor() {
    let mut endpoint = endpoint();
    let session = endpoint.request().session;
    for version in [
        ProtocolVersion::V1_4,
        ProtocolVersion { major: 2, minor: 0 },
    ] {
        let request = ProjectionRequest {
            version,
            ..endpoint.request()
        };
        assert_eq!(
            endpoint.snapshot(request),
            Err(ChronicleEndpointError::UnsupportedProtocol)
        );
        let cursor = ResumeRequest::new(session.clone(), SceneEpoch(7), Revision(11));
        assert_eq!(
            endpoint.resume_at(cursor, version),
            Err(ChronicleEndpointError::UnsupportedProtocol)
        );
    }
}
