# Worked explanations, ctuk (seed-0 models; deployed open-set frames)

## SequentialCBM

Rejection threshold tau = 29.8 (95th percentile of known validation scores; flows tied with tau are rejected with probability 0.00, so examples are drawn from untied flows).

### known flow, classified correctly

True label: DDoS. Predicted: **DDoS**, margin 1.16 over Okiru (bias +0.51).

| concept | predicted | declared (from features) | contribution to margin |
|---|---|---|---|
| is_asymmetric | 1.00 | 1 | +0.57 |
| is_high_rate | 1.00 | 1 | +0.24 |
| is_short_connection | 1.00 | 1 | -0.16 |
| is_single_packet_probe | 0.00 | 0 | -0.00 |
| is_syn_heavy | 0.00 | 0 | +0.00 |
| is_beaconing | 0.00 | 0 | +0.00 |
| is_persistent | 0.00 | 0 | +0.00 |
| is_incomplete_handshake | 0.00 | 0 | -0.00 |

Smallest concept change that alters the class: is_single_packet_probe=1 -> Okiru (1 flip).
Open-set: distance 1.28 to the nearest class mean (DDoS) vs tau 29.8: **accepted**. Largest terms: is_short_connection 46% (flow 1.00, class mean 0.71); is_high_rate 23% (flow 1.00, class mean 0.71); is_syn_heavy 18% (flow 0.00, class mean 0.20).

### known flow, misclassified

True label: Benign. Predicted: **Okiru**, margin 0.09 over Benign (bias -0.21).

| concept | predicted | declared (from features) | contribution to margin |
|---|---|---|---|
| is_single_packet_probe | 1.00 | 1 | +0.30 |
| is_short_connection | 0.00 | 0 | +0.00 |
| is_beaconing | 0.00 | 0 | -0.00 |
| is_persistent | 0.00 | 0 | -0.00 |
| is_high_rate | 0.00 | 0 | +0.00 |
| is_incomplete_handshake | 0.00 | 0 | -0.00 |
| is_syn_heavy | 0.00 | 0 | +0.00 |
| is_asymmetric | 0.00 | 0 | +0.00 |

Smallest concept change that alters the class: is_single_packet_probe=0 -> DDoS (1 flip).
Open-set: distance 0.8 to the nearest class mean (Okiru) vs tau 29.8: **accepted**. Largest terms: is_high_rate 108% (flow 0.00, class mean 0.22); is_single_packet_probe 68% (flow 1.00, class mean 0.78); is_beaconing 0% (flow 0.00, class mean 0.00).

### held-out flow, rejected as unknown

True label: Attack. Predicted: **Benign**, margin 1.21 over Okiru (bias +0.21).

| concept | predicted | declared (from features) | contribution to margin |
|---|---|---|---|
| is_persistent | 0.65 | 1 | +1.29 |
| is_single_packet_probe | 1.00 | 0 | -0.30 |
| is_incomplete_handshake | 0.00 | 0 | +0.00 |
| is_high_rate | 0.00 | 0 | -0.00 |
| is_syn_heavy | 0.00 | 0 | -0.00 |
| is_beaconing | 0.00 | 0 | +0.00 |
| is_short_connection | 0.00 | 0 | -0.00 |
| is_asymmetric | 0.00 | 0 | -0.00 |

Smallest concept change that alters the class: is_persistent=0 -> Okiru (1 flip).
Open-set: distance 57 to the nearest class mean (Benign) vs tau 29.8: **rejected**. Largest terms: is_persistent 78% (flow 0.65, class mean 0.13); is_asymmetric 17% (flow 0.00, class mean 0.13); is_incomplete_handshake 7% (flow 0.00, class mean 0.27).

### held-out flow, accepted as a known class

True label: C&C-HeartBeat-Attack. Predicted: **DDoS**, margin 1.16 over Okiru (bias +0.51).

| concept | predicted | declared (from features) | contribution to margin |
|---|---|---|---|
| is_asymmetric | 1.00 | 0 | +0.57 |
| is_high_rate | 1.00 | 1 | +0.24 |
| is_short_connection | 1.00 | 0 | -0.16 |
| is_single_packet_probe | 0.00 | 0 | -0.00 |
| is_syn_heavy | 0.00 | 0 | +0.00 |
| is_beaconing | 0.00 | 0 | +0.00 |
| is_persistent | 0.00 | 0 | +0.00 |
| is_incomplete_handshake | 0.00 | 0 | -0.00 |

Smallest concept change that alters the class: is_single_packet_probe=1 -> Okiru (1 flip).
Open-set: distance 1.28 to the nearest class mean (DDoS) vs tau 29.8: **accepted**. Largest terms: is_short_connection 46% (flow 1.00, class mean 0.71); is_high_rate 23% (flow 1.00, class mean 0.71); is_syn_heavy 18% (flow 0.00, class mean 0.20).

## NeSy-NIDS

Gate alpha = 0.368; rejection threshold tau = 19.9 (flows tied with tau are rejected with probability 0.60; examples are drawn from untied flows). Rules (learned thresholds):

- `ddos_high_rate`: Rate > 1000
- `cc_heartbeat_beaconing`: IAT > 1.331 and IAT < 4.504 and Rate > -0.3224 and Rate < 5.07
- `benign_single_probe`: orig_pkts < 1.924 and Rate < 100
- `okiru_low_rate`: Rate < 500 and duration < 2.619
- `asymmetric_flood`: resp_pkts < 0.937 and orig_pkts > 1.058
- `persistent_connection`: duration > 2.49
- `incomplete_handshake`: syn_count > 2.258 and fin_count < 1.141
- `ddos_short_burst`: Rate > 1000 and duration < 0.101

### NeSy-NIDS: known flow, classified correctly

True label: Benign. Predicted: **Benign** over C&C-HeartBeat: margin +9.48 = rules +0.36 + neural +9.12.

| rule | fires (hard) | contribution to margin |
|---|---|---|
| cc_heartbeat_beaconing | 1 | +0.108 |
| asymmetric_flood | 1 | +0.091 |
| persistent_connection | 1 | +0.090 |
| incomplete_handshake | 1 | +0.046 |
| okiru_low_rate | 0 | +0.000 |
| benign_single_probe | 0 | +0.000 |
| ddos_high_rate | 0 | -0.000 |
| ddos_short_burst | 0 | +0.000 |

Rules fired: cc_heartbeat_beaconing, asymmetric_flood, persistent_connection, incomplete_handshake. Open-set: distance 4.01 to C&C-HeartBeat vs tau 19.9: **accepted**. Largest terms: okiru_low_rate 79% (flow 0, class rate 0.61); asymmetric_flood 39% (flow 1, class rate 0.53); persistent_connection 35% (flow 1, class rate 0.38).

### NeSy-NIDS: known flow, misclassified

True label: Okiru. Predicted: **DDoS** over Okiru: margin +1.15 = rules +0.16 + neural +0.99.

| rule | fires (hard) | contribution to margin |
|---|---|---|
| asymmetric_flood | 1 | +0.121 |
| ddos_high_rate | 1 | +0.056 |
| ddos_short_burst | 1 | -0.005 |
| incomplete_handshake | 0 | +0.003 |
| persistent_connection | 0 | +0.000 |
| okiru_low_rate | 0 | -0.000 |
| cc_heartbeat_beaconing | 0 | +0.000 |
| benign_single_probe | 0 | -0.000 |

Rules fired: ddos_high_rate, asymmetric_flood, ddos_short_burst. Open-set: distance 0.992 to DDoS vs tau 19.9: **accepted**. Largest terms: ddos_short_burst 59% (flow 1, class rate 0.71); cc_heartbeat_beaconing 17% (flow 0, class rate 0.13); ddos_high_rate 14% (flow 1, class rate 0.71).

### NeSy-NIDS: held-out flow, rejected as unknown

True label: C&C-HeartBeat-Attack. Predicted: **C&C-HeartBeat** over Benign: margin +0.79 = rules -0.07 + neural +0.87.

| rule | fires (hard) | contribution to margin |
|---|---|---|
| incomplete_handshake | 1 | -0.046 |
| okiru_low_rate | 1 | -0.001 |
| cc_heartbeat_beaconing | 0 | -0.000 |
| asymmetric_flood | 0 | -0.000 |
| persistent_connection | 0 | -0.000 |
| benign_single_probe | 0 | -0.000 |
| ddos_high_rate | 0 | +0.000 |
| ddos_short_burst | 0 | -0.000 |

Rules fired: okiru_low_rate, incomplete_handshake. Open-set: distance 180 to C&C-HeartBeat vs tau 19.9: **rejected**. Largest terms: asymmetric_flood 47% (flow 0, class rate 0.53); benign_single_probe 42% (flow 0, class rate 0.45); cc_heartbeat_beaconing 6% (flow 0, class rate 0.78).

### NeSy-NIDS: held-out flow, accepted as a known class

True label: C&C. Predicted: **C&C-HeartBeat** over Benign: margin +7.54 = rules -0.36 + neural +7.90.

| rule | fires (hard) | contribution to margin |
|---|---|---|
| cc_heartbeat_beaconing | 1 | -0.108 |
| asymmetric_flood | 1 | -0.091 |
| persistent_connection | 1 | -0.090 |
| incomplete_handshake | 1 | -0.046 |
| okiru_low_rate | 0 | -0.000 |
| benign_single_probe | 0 | -0.000 |
| ddos_high_rate | 0 | +0.000 |
| ddos_short_burst | 0 | -0.000 |

Rules fired: cc_heartbeat_beaconing, asymmetric_flood, persistent_connection, incomplete_handshake. Open-set: distance 4.01 to C&C-HeartBeat vs tau 19.9: **accepted**. Largest terms: okiru_low_rate 79% (flow 0, class rate 0.61); asymmetric_flood 39% (flow 1, class rate 0.53); persistent_connection 35% (flow 1, class rate 0.38).
