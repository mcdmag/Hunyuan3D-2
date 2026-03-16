# Create `tests/test_mac_pipeline.py` with the following tests:

Integration test suite covers the full pipeline.

```mermaid
flowchart TD
    A[test_device_resolver] --> B[test_pipeline_lazy_load]
    B --> C[test_shape_generation]
    C --> D[test_simplify_for_zepeto]
    D --> E[test_second_generation_no_oom]
    C -->|validates| F[mesh vertices > 100]
    C -->|validates| G[bounding box volume > 0]
    C -->|validates| H[GLB export succeeds]
    E -->|validates| I[no OOM on 2nd run]
```
