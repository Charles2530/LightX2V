# 分类别速度

单卡RTX5090、16prompt×3seed；每行n为该类实际样本数，平均请求包括编码、DiT、VAE和保存，预热/加载除外。资源仅边界协议。

| 方案 | 类别/任务 | n | 请求均值 / s | DiT均值 / s |
|---|---|---:|---:|---:|
| HHHH | environment | 12 | 31.399 | 25.211 |
| HHHH | face_speech | 15 | 27.902 | 22.160 |
| HHHH | motion | 21 | 30.490 | 24.422 |
| HHHH | multiple_people | 18 | 29.514 | 23.574 |
| HHHH | music | 12 | 31.356 | 25.171 |
| HHHH | text | 9 | 29.234 | 23.342 |
| HHHH | texture | 21 | 29.430 | 23.500 |
| HHHH | t2av | 18 | 37.231 | 30.219 |
| HHHH | i2av | 15 | 30.246 | 24.083 |
| HHHH | fl2av | 15 | 20.652 | 16.069 |
| LLHH050 | environment | 12 | 21.857 | 15.666 |
| LLHH050 | face_speech | 15 | 19.580 | 13.881 |
| LLHH050 | motion | 21 | 21.244 | 15.145 |
| LLHH050 | multiple_people | 18 | 20.608 | 14.656 |
| LLHH050 | music | 12 | 21.783 | 15.579 |
| LLHH050 | text | 9 | 20.531 | 14.619 |
| LLHH050 | texture | 21 | 20.624 | 14.647 |
| LLHH050 | t2av | 18 | 25.512 | 18.532 |
| LLHH050 | i2av | 15 | 21.325 | 15.088 |
| LLHH050 | fl2av | 15 | 14.798 | 10.229 |
| LLHH050_BUMP010 | environment | 12 | 21.790 | 15.648 |
| LLHH050_BUMP010 | face_speech | 15 | 19.537 | 13.862 |
| LLHH050_BUMP010 | motion | 21 | 21.199 | 15.164 |
| LLHH050_BUMP010 | multiple_people | 18 | 20.551 | 14.647 |
| LLHH050_BUMP010 | music | 12 | 21.771 | 15.614 |
| LLHH050_BUMP010 | text | 9 | 20.417 | 14.571 |
| LLHH050_BUMP010 | texture | 21 | 20.565 | 14.643 |
| LLHH050_BUMP010 | t2av | 18 | 25.508 | 18.541 |
| LLHH050_BUMP010 | i2av | 15 | 21.215 | 15.065 |
| LLHH050_BUMP010 | fl2av | 15 | 14.742 | 10.229 |
| LLLH050 | environment | 12 | 17.079 | 10.910 |
| LLLH050 | face_speech | 15 | 15.389 | 9.727 |
| LLLH050 | motion | 21 | 16.599 | 10.527 |
| LLLH050 | multiple_people | 18 | 16.127 | 10.216 |
| LLLH050 | music | 12 | 17.006 | 10.799 |
| LLLH050 | text | 9 | 16.027 | 10.150 |
| LLLH050 | texture | 21 | 16.120 | 10.207 |
| LLLH050 | t2av | 18 | 19.718 | 12.731 |
| LLLH050 | i2av | 15 | 16.657 | 10.506 |
| LLLH050 | fl2av | 15 | 11.865 | 7.327 |
| HHH | environment | 12 | 25.040 | 18.890 |
| HHH | face_speech | 15 | 22.291 | 16.621 |
| HHH | motion | 21 | 24.280 | 18.264 |
| HHH | multiple_people | 18 | 23.501 | 17.610 |
| HHH | music | 12 | 24.902 | 18.782 |
| HHH | text | 9 | 23.424 | 17.565 |
| HHH | texture | 21 | 23.547 | 17.633 |
| HHH | t2av | 18 | 29.557 | 22.624 |
| HHH | i2av | 15 | 24.235 | 18.086 |
| HHH | fl2av | 15 | 16.546 | 12.018 |
| HH | environment | 12 | 18.707 | 12.576 |
| HH | face_speech | 15 | 16.741 | 11.096 |
| HH | motion | 21 | 18.205 | 12.171 |
| HH | multiple_people | 18 | 17.690 | 11.799 |
| HH | music | 12 | 18.715 | 12.560 |
| HH | text | 9 | 17.569 | 11.721 |
| HH | texture | 21 | 17.655 | 11.754 |
| HH | t2av | 18 | 21.987 | 15.069 |
| HH | i2av | 15 | 18.196 | 12.055 |
| HH | fl2av | 15 | 12.595 | 8.055 |
