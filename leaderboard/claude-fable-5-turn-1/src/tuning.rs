// Tuning history (QPS @ recall, 1000-query benchmark):
// NLIST=1024  NPROBE=36  f32 scan:            1304 @ 0.981
// NLIST=4096  NPROBE=36  f32 scan:            2185 @ 0.967
// NLIST=4096  NPROBE=36  SQ8 u8 scan+rerank:  4377 @ 0.978
// NLIST=4096  QSUPER coarse probe, NPROBE=56: 6163 @ 0.958
// NLIST=8192  NPROBE=88 QSUPER=22:            6285 @ 0.961
// + VNNI dot scan:                            6927 @ 0.961
// + VNNI centroid scoring:                    7555 @ 0.960
