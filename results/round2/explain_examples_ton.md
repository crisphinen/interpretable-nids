# Worked explanations, ton (seed-0 models; deployed open-set frames)

## SequentialCBM

Rejection threshold tau = 20.8 (95th percentile of known validation scores; flows tied with tau are rejected with probability 0.88, so examples are drawn from untied flows).

### known flow, classified correctly

True label: scanning. Predicted: **scanning**, margin 1.22 over normal (bias -2.15).

| concept | predicted | declared (from features) | contribution to margin |
|---|---|---|---|
| is_incomplete_handshake | 1.00 | 1 | +2.22 |
| is_single_packet_probe | 1.00 | 1 | +1.70 |
| is_short_connection | 1.00 | 1 | -0.54 |
| is_asymmetric | 0.00 | 0 | -0.00 |
| is_high_rate | 0.00 | 0 | +0.00 |
| is_responsive | 0.00 | 0 | -0.00 |
| is_web_service | 0.00 | 0 | -0.00 |
| is_persistent | 0.00 | 0 | +0.00 |

Smallest concept change that alters the class: is_single_packet_probe=0 -> normal (1 flip).
Open-set: distance 1.06 to the nearest class mean (scanning) vs tau 20.8: **accepted**. Largest terms: is_responsive 67% (flow 0.00, class mean 0.29); is_high_rate 30% (flow 0.00, class mean 0.21); is_incomplete_handshake 4% (flow 1.00, class mean 0.94).

### known flow, misclassified

True label: normal. Predicted: **scanning**, margin 1.23 over normal (bias -2.15).

| concept | predicted | declared (from features) | contribution to margin |
|---|---|---|---|
| is_incomplete_handshake | 1.00 | 1 | +2.22 |
| is_single_packet_probe | 1.00 | 1 | +1.70 |
| is_short_connection | 1.00 | 1 | -0.54 |
| is_asymmetric | 0.00 | 0 | -0.00 |
| is_high_rate | 0.00 | 0 | +0.00 |
| is_responsive | 0.00 | 0 | -0.00 |
| is_web_service | 0.00 | 0 | -0.00 |
| is_persistent | 0.00 | 0 | +0.00 |

Smallest concept change that alters the class: is_single_packet_probe=0 -> normal (1 flip).
Open-set: distance 1.06 to the nearest class mean (scanning) vs tau 20.8: **accepted**. Largest terms: is_responsive 67% (flow 0.00, class mean 0.29); is_high_rate 30% (flow 0.00, class mean 0.21); is_incomplete_handshake 4% (flow 1.00, class mean 0.94).

### held-out flow, rejected as unknown

True label: ransomware. Predicted: **ddos**, margin 0.23 over normal (bias -1.99).

| concept | predicted | declared (from features) | contribution to margin |
|---|---|---|---|
| is_responsive | 1.00 | 1 | +1.68 |
| is_incomplete_handshake | 1.00 | 1 | +1.03 |
| is_short_connection | 0.96 | 1 | -0.63 |
| is_high_rate | 0.07 | 0 | +0.14 |
| is_single_packet_probe | 0.01 | 0 | -0.01 |
| is_asymmetric | 0.00 | 0 | -0.00 |
| is_web_service | 0.00 | 0 | -0.00 |
| is_persistent | 0.00 | 0 | +0.00 |

Smallest concept change that alters the class: is_short_connection=0 -> injection (1 flip).
Open-set: distance 48.1 to the nearest class mean (ddos) vs tau 20.8: **rejected**. Largest terms: is_short_connection 51% (flow 0.96, class mean 0.44); is_high_rate 30% (flow 0.07, class mean 0.34); is_incomplete_handshake 11% (flow 1.00, class mean 0.43).

### held-out flow, accepted as a known class

True label: ransomware. Predicted: **normal**, margin 0.99 over scanning (bias +2.15).

| concept | predicted | declared (from features) | contribution to margin |
|---|---|---|---|
| is_single_packet_probe | 1.00 | 1 | -1.70 |
| is_short_connection | 1.00 | 1 | +0.54 |
| is_asymmetric | 0.00 | 0 | +0.00 |
| is_high_rate | 0.00 | 0 | -0.00 |
| is_responsive | 0.00 | 0 | +0.00 |
| is_incomplete_handshake | 0.00 | 0 | -0.00 |
| is_web_service | 0.00 | 0 | +0.00 |
| is_persistent | 0.00 | 0 | -0.00 |

Smallest concept change that alters the class: is_incomplete_handshake=1 -> scanning (1 flip).
Open-set: distance 7.21 to the nearest class mean (normal) vs tau 20.8: **accepted**. Largest terms: is_single_packet_probe 49% (flow 1.00, class mean 0.46); is_incomplete_handshake 33% (flow 0.00, class mean 0.44); is_responsive 32% (flow 0.00, class mean 0.34).
