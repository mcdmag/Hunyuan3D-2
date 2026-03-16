# Run `python -c "import inspect; from hy3dgen.shapegen.pipelines import Hunyuan3DDiTPipeline; src = inspect.getsource(Hunyuan3DDiTPipeline.enable_flashvdm); assert 'free_model' in src, 'free_model not found in enable_flashvdm'; assert src.count(\"device='cpu'\") >= 2, 'Both VAE loads must use device=cpu'; print('enable_flashvdm patch verified')"` — prints verified message

Verification.

```mermaid
flowchart LR
    A[inspect] --> B[free_model found] --> C[device=cpu x2] --> D[verified]
```
