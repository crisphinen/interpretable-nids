# Worked explanations, cicr (seed-0 models; deployed open-set frames)

## SequentialCBM

Rejection threshold tau = 24.9 (95th percentile of known validation scores; flows tied with tau are rejected with probability 0.17, so examples are drawn from untied flows).

### known flow, classified correctly

True label: Mirai-greeth_flood. Predicted: **Mirai-greeth_flood**, margin 3.30 over Benign_Final (bias -3.37).

| concept | predicted | declared (from features) | contribution to margin |
|---|---|---|---|
| is_udp_dominant | 1.00 | 1 | +3.53 |
| is_short_connection | 1.00 | 1 | +2.35 |
| is_large_payload | 1.00 | 1 | +0.79 |
| is_syn_flood | 0.00 | 0 | +0.00 |
| is_port_scan | 0.00 | 0 | +0.00 |
| is_persistent | 0.00 | 0 | -0.00 |
| is_high_rate | 0.00 | 0 | -0.00 |
| is_high_variance | 0.00 | 0 | -0.00 |

Smallest concept change that alters the class: is_udp_dominant=0 -> Benign_Final (1 flip).
Open-set: distance 0.0138 to the nearest class mean (Mirai-greeth_flood) vs tau 24.9: **accepted**. Largest terms: is_large_payload 62% (flow 1.00, class mean 0.98); is_persistent 35% (flow 0.00, class mean 0.02); is_high_variance 3% (flow 0.00, class mean 0.00).

### known flow, misclassified

True label: VulnerabilityScan. Predicted: **Benign_Final**, margin 0.00 over VulnerabilityScan (bias -0.00).

| concept | predicted | declared (from features) | contribution to margin |
|---|---|---|---|
| is_short_connection | 0.03 | 0 | +0.01 |
| is_persistent | 0.00 | 0 | -0.00 |
| is_large_payload | 0.00 | 0 | +0.00 |
| is_syn_flood | 0.00 | 0 | +0.00 |
| is_high_variance | 0.00 | 0 | -0.00 |
| is_port_scan | 0.00 | 0 | -0.00 |
| is_udp_dominant | 0.00 | 0 | -0.00 |
| is_high_rate | 0.00 | 0 | -0.00 |

Smallest concept change that alters the class: is_port_scan=1 -> Recon-PortScan (1 flip).
Open-set: distance 2.32 to the nearest class mean (VulnerabilityScan) vs tau 24.9: **accepted**. Largest terms: is_persistent 63% (flow 0.00, class mean 0.35); is_udp_dominant 18% (flow 0.00, class mean 0.09); is_short_connection 10% (flow 0.03, class mean 0.15).

### held-out flow, rejected as unknown

True label: DoS-HTTP_Flood. Predicted: **Recon-PortScan**, margin 2.37 over DDoS-SYN_Flood (bias +2.57).

| concept | predicted | declared (from features) | contribution to margin |
|---|---|---|---|
| is_short_connection | 1.00 | 1 | -1.54 |
| is_port_scan | 1.00 | 1 | +1.35 |
| is_persistent | 0.00 | 0 | +0.00 |
| is_high_variance | 0.00 | 0 | +0.00 |
| is_large_payload | 0.00 | 0 | +0.00 |
| is_syn_flood | 0.00 | 0 | -0.00 |
| is_high_rate | 0.00 | 0 | -0.00 |
| is_udp_dominant | 0.00 | 0 | -0.00 |

Smallest concept change that alters the class: is_syn_flood=1 -> DDoS-SYN_Flood (1 flip).
Open-set: distance 25.1 to the nearest class mean (Recon-PortScan) vs tau 24.9: **rejected**. Largest terms: is_port_scan 94% (flow 1.00, class mean 0.14); is_short_connection 4% (flow 1.00, class mean 0.46); is_high_rate 2% (flow 0.00, class mean 0.13).

### held-out flow, accepted as a known class

True label: Recon-PingSweep. Predicted: **VulnerabilityScan**, margin 0.00 over Benign_Final (bias +0.00).

| concept | predicted | declared (from features) | contribution to margin |
|---|---|---|---|
| is_short_connection | 0.00 | 0 | -0.00 |
| is_persistent | 0.00 | 0 | +0.00 |
| is_large_payload | 0.00 | 0 | -0.00 |
| is_syn_flood | 0.00 | 0 | -0.00 |
| is_port_scan | 0.00 | 0 | +0.00 |
| is_high_variance | 0.00 | 0 | +0.00 |
| is_udp_dominant | 0.00 | 0 | +0.00 |
| is_high_rate | 0.00 | 0 | +0.00 |

Smallest concept change that alters the class: is_port_scan=1 -> Recon-PortScan (1 flip).
Open-set: distance 2.43 to the nearest class mean (VulnerabilityScan) vs tau 24.9: **accepted**. Largest terms: is_persistent 61% (flow 0.00, class mean 0.35); is_udp_dominant 17% (flow 0.00, class mean 0.09); is_short_connection 14% (flow 0.00, class mean 0.15).

## NeSy-NIDS

Gate alpha = 0.320; rejection threshold tau = 21 (flows tied with tau are rejected with probability 0.56; examples are drawn from untied flows). Rules (learned thresholds, raw units):

- `syn_flood_ddos`: rate > -2.261e+04 and syn_count > 44.89
- `udp_mirai_flood`: tcp < 0.2427 and rate > 1622
- `recon_port_scan`: rst_count > 4.196
- `vuln_scan`: fin_count > 0.7446 and rate > 1.914e+04
- `benign_low_rate`: rate < 1.063e+04 and syn_count < 23.86
- `large_payload_flood`: avg > 396.5 and udp > 0.05688
- `high_entropy_scan`: variance > 4.597e+05 and rst_count > 1.491
- `short_connection_flood`: iat < 5.155 and rate > 7594

### NeSy-NIDS: known flow, classified correctly

True label: DDoS-SYN_Flood. Predicted: **DDoS-SYN_Flood** over VulnerabilityScan: margin +14.46 = rules +0.32 + neural +14.13.

| rule | fires (hard) | contribution to margin |
|---|---|---|
| syn_flood_ddos | 1 | +0.258 |
| short_connection_flood | 1 | +0.035 |
| high_entropy_scan | 0 | -0.000 |
| large_payload_flood | 0 | -0.000 |
| vuln_scan | 0 | +0.000 |
| recon_port_scan | 0 | -0.000 |
| udp_mirai_flood | 0 | +0.000 |
| benign_low_rate | 0 | -0.000 |

Rules fired: syn_flood_ddos, short_connection_flood. Open-set: distance 0.238 to DDoS-SYN_Flood vs tau 21: **accepted**. Largest terms: short_connection_flood 77% (flow 1, class rate 0.91); recon_port_scan 10% (flow 0, class rate 0.03); vuln_scan 10% (flow 0, class rate 0.01).

### NeSy-NIDS: known flow, misclassified

True label: Recon-PortScan. Predicted: **VulnerabilityScan** over Recon-PortScan: margin +0.02 = rules -0.01 + neural +0.03.

| rule | fires (hard) | contribution to margin |
|---|---|---|
| short_connection_flood | 0 | -0.033 |
| benign_low_rate | 1 | +0.013 |
| large_payload_flood | 0 | +0.000 |
| high_entropy_scan | 0 | +0.000 |
| syn_flood_ddos | 0 | -0.000 |
| recon_port_scan | 0 | -0.000 |
| udp_mirai_flood | 0 | +0.000 |
| vuln_scan | 0 | -0.000 |

Rules fired: benign_low_rate. Open-set: distance 0.108 to VulnerabilityScan vs tau 21: **accepted**. Largest terms: large_payload_flood 50% (flow 0, class rate 0.05); benign_low_rate 27% (flow 1, class rate 0.95); short_connection_flood 17% (flow 0, class rate 0.06).

### NeSy-NIDS: held-out flow, rejected as unknown

True label: Mirai-udpplain. Predicted: **Mirai-greeth_flood** over VulnerabilityScan: margin +4.32 = rules +0.21 + neural +4.11.

| rule | fires (hard) | contribution to margin |
|---|---|---|
| udp_mirai_flood | 1 | +0.188 |
| short_connection_flood | 1 | -0.041 |
| benign_low_rate | 0 | +0.030 |
| large_payload_flood | 1 | -0.009 |
| high_entropy_scan | 0 | +0.000 |
| syn_flood_ddos | 0 | +0.000 |
| recon_port_scan | 0 | -0.000 |
| vuln_scan | 0 | +0.000 |

Rules fired: udp_mirai_flood, large_payload_flood, short_connection_flood. Open-set: distance 35.7 to Mirai-greeth_flood vs tau 21: **rejected**. Largest terms: large_payload_flood 60% (flow 1, class rate 0.01); benign_low_rate 42% (flow 0, class rate 0.90); udp_mirai_flood 1% (flow 1, class rate 0.91).

### NeSy-NIDS: held-out flow, accepted as a known class

True label: DDoS-ICMP_Fragmentation. Predicted: **Mirai-greeth_flood** over VulnerabilityScan: margin +7.05 = rules +0.20 + neural +6.85.

| rule | fires (hard) | contribution to margin |
|---|---|---|
| udp_mirai_flood | 1 | +0.115 |
| benign_low_rate | 1 | +0.065 |
| short_connection_flood | 0 | -0.017 |
| large_payload_flood | 0 | -0.001 |
| high_entropy_scan | 0 | +0.000 |
| syn_flood_ddos | 0 | +0.000 |
| recon_port_scan | 0 | -0.000 |
| vuln_scan | 0 | +0.000 |

Rules fired: udp_mirai_flood, benign_low_rate. Open-set: distance 1.24 to Mirai-greeth_flood vs tau 21: **accepted**. Largest terms: short_connection_flood 65% (flow 0, class rate 0.24); udp_mirai_flood 45% (flow 1, class rate 0.91); large_payload_flood 0% (flow 0, class rate 0.01).
