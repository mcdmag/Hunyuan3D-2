# Error handling: catch `httpx.ConnectError` and `httpx.TimeoutException` in each tool that calls the HTTP server. Raise `RuntimeError` with a message that includes the server address and the command to start it. (See concrete patterns in Tool 1 and Tool 2 above.)

Error handling.

```mermaid
flowchart LR
    A[httpx call] --> B{error?}
    B -->|ConnectError| C[RuntimeError: start server]
    B -->|Timeout| D[RuntimeError: timeout]
```
