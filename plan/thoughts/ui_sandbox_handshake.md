1. api and cloud must be cleaned up in terms of DB and schemas. constans
    1.1 clear migration rules controlled throught make, or whateve. (done).

2. the sandbox can connect to both the ckoud api/either prod or dev
    2.1 or run with its own coordinator to add modules that dont need actual networking or auth to the cloud service


3. hub <-> cloud handshake? when is this happeing?

4. preflight must ensure leases. estimate a layout of the land and see how to allocate. we already support pp stages and shard dims. we should be abel to extend the sharding beyond 2, and at different levels.