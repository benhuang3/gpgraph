import gpgraph
import numpy as np

row = np.array([0, 2, 3], dtype=np.uint64)
col = np.array([1, 2, 0], dtype=np.uint32)

gpgraph.init()
depth = gpgraph.bfs(row, col, source=0)
print(depth)
gpgraph.finalize()
