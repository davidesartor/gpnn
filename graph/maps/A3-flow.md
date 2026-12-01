# A3-flow: relation map

28 notes in this cluster; 27 have at least one relation edge and are shown. 9 papers from other clusters (or without a note) that connect to it are also shown, coloured by their cluster. 54 edges drawn (23 stated, 31 reviewer-inferred; 39 within the cluster).

Arrows point from the later paper to the earlier one it relates to (citing → cited). **Solid** = relation stated in a snippet/README/abstract (not a verified citation); **dashed** = reviewer-inferred. Unlabelled arrows are loose relations ("related", "parallel", "consistent with"). No arrow comes from a parsed reference list (none exist, see ../README.md).

```mermaid
flowchart LR
  n_2602_16813["FLM / FMLM<br/>2602.16813"]:::c_A3_flow
  n_2406_07507["Flow Map Matching<br/>2406.07507"]:::c_A3_flow
  n_2209_03003["Rectified Flow<br/>2209.03003"]:::c_A3_flow
  n_2209_15571["Stoch. Interpolants<br/>2209.15571"]:::c_A3_flow
  n_2210_02747["Flow Matching<br/>2210.02747"]:::c_A3_flow
  n_2407_15595["Discrete Flow Matching<br/>2407.15595"]:::c_A3_flow
  n_2602_12233["Categorical Flow Maps<br/>2602.12233"]:::c_A3_flow
  n_2303_08797["Stoch. Interp. framework<br/>2303.08797"]:::c_A3_flow
  n_2402_04997["Discrete flows (Campbell)<br/>2402.04997"]:::c_A3_flow
  n_2412_03487["Kinetic-optimal DFM<br/>2412.03487"]:::c_A3_flow
  n_2604_09784["Discrete Flow Maps<br/>2604.09784"]:::c_A3_flow
  n_2605_11125["S-FLM<br/>2605.11125"]:::c_A3_flow
  n_2608_22244["Untied self-cond.<br/>2608.22244"]:::c_A3_flow
  n_2610_00497["Gumbel Straight Flow<br/>2610.00497"]:::c_A3_flow
  n_2610_19628["SC for deep seq. reasoning<br/>2610.19628"]:::c_A3_flow
  n_2410_12557["Shortcut models<br/>2410.12557"]:::c_A3_flow
  n_2505_13447["MeanFlow<br/>2505.13447"]:::c_A3_flow
  n_2505_18825["Flow-map self-distill<br/>2505.18825"]:::c_A3_flow
  n_2604_11748["LangFlow<br/>2604.11748"]:::c_A3_flow
  n_2605_10938["ELF<br/>2605.10938"]:::c_A3_flow
  n_2606_27617["MLFM<br/>2606.27617"]:::c_A3_flow
  n_2610_09416["Efficient FLM reasoning<br/>2610.09416"]:::c_A3_flow
  n_2610_28559["Lafa<br/>2610.28559"]:::c_A3_flow
  n_2610_42018["aFMLM<br/>2610.42018"]:::c_A3_flow
  n_2605_07820["Scaling CFM<br/>2605.07820"]:::c_A3_flow
  n_2606_24773["FMLM+<br/>2606.24773"]:::c_A3_flow
  n_2610_06666["FLaRe<br/>2610.06666"]:::c_A3_flow
  n_2607_00714["SC-FMLM (FMLM*)<br/>2607.00714"]:::c_A2_looped_diffusion
  n_2610_09759["Unrolled Flow Models<br/>2610.09759"]:::c_C_recursive_reasoners
  n_2606_29150["FRM<br/>2606.29150"]:::c_A2_looped_diffusion
  n_2506_10892["Duo<br/>2506.10892"]:::c_A1_diffusion_lm
  n_2211_15089["CDCD<br/>2211.15089"]:::c_A1_diffusion_lm
  n_2403_16995["2403.16995<br/>2403.16995"]:::c_none
  n_2412_17153["2412.17153<br/>2412.17153"]:::c_none
  n_2510_04573["2510.04573<br/>2510.04573"]:::c_none
  n_2610_27641["2610.27641<br/>2610.27641"]:::c_none
  n_2209_03003 -.-> n_2209_15571
  n_2209_03003 -.-> n_2210_02747
  n_2210_02747 -.-> n_2209_15571
  n_2303_08797 --> n_2209_03003
  n_2303_08797 -.->|extends| n_2209_15571
  n_2403_16995 -.->|builds on| n_2209_03003
  n_2406_07507 -->|builds on| n_2209_15571
  n_2406_07507 -->|builds on| n_2303_08797
  n_2407_15595 -.->|extends| n_2210_02747
  n_2407_15595 -.-> n_2402_04997
  n_2410_12557 -.-> n_2406_07507
  n_2412_03487 -.->|extends| n_2210_02747
  n_2412_03487 -.->|extends| n_2402_04997
  n_2412_03487 -.->|extends| n_2407_15595
  n_2505_13447 -.-> n_2406_07507
  n_2505_13447 -.-> n_2410_12557
  n_2505_18825 -->|extends| n_2406_07507
  n_2602_12233 -.->|builds on| n_2406_07507
  n_2602_12233 -.->|builds on| n_2505_18825
  n_2602_12233 --> n_2602_16813
  n_2602_16813 -.->|builds on| n_2210_02747
  n_2602_16813 -->|compares| n_2402_04997
  n_2602_16813 -.->|builds on| n_2406_07507
  n_2602_16813 -->|compares| n_2407_15595
  n_2602_16813 -->|builds on| n_2506_10892
  n_2604_09784 -.->|builds on| n_2406_07507
  n_2604_09784 --> n_2602_12233
  n_2604_09784 --> n_2602_16813
  n_2604_11748 -.-> n_2211_15089
  n_2605_07820 -->|extends| n_2602_12233
  n_2605_11125 -.->|compares| n_2602_16813
  n_2606_24773 -->|extends| n_2602_16813
  n_2606_27617 -->|builds on| n_2209_15571
  n_2606_27617 -.-> n_2602_16813
  n_2607_00714 -.->|compares| n_2407_15595
  n_2607_00714 -->|extends| n_2602_16813
  n_2607_00714 -->|builds on| n_2605_10938
  n_2608_22244 -->|extends| n_2604_11748
  n_2608_22244 -->|extends| n_2605_10938
  n_2608_22244 -.-> n_2607_00714
  n_2610_00497 -.->|builds on| n_2209_03003
  n_2610_00497 --> n_2412_17153
  n_2610_00497 --> n_2602_16813
  n_2610_06666 --> n_2510_04573
  n_2610_09416 -.-> n_2602_16813
  n_2610_09416 -.-> n_2610_09759
  n_2610_09759 -.-> n_2605_11125
  n_2610_19628 -.-> n_2606_29150
  n_2610_19628 -.-> n_2607_00714
  n_2610_19628 -.-> n_2610_09759
  n_2610_27641 -->|builds on| n_2605_11125
  n_2610_28559 -->|extends| n_2602_16813
  n_2610_28559 -.->|extends| n_2610_42018
  n_2610_42018 -->|extends| n_2602_16813
  classDef c_A1_diffusion_lm fill:#cfe2ff,stroke:#3d6bb3,color:#111
  classDef c_A2_looped_diffusion fill:#b6d7a8,stroke:#4c8a2e,color:#111
  classDef c_A3_flow fill:#d9d2e9,stroke:#674ea7,color:#111
  classDef c_C_recursive_reasoners fill:#f4cccc,stroke:#a61c00,color:#111
  classDef c_none fill:#eeeeee,stroke:#888888,color:#111
```

**Isolated (no relation edges, not drawn):** `2610.37115` SERF

Colour key: A1-diffusion-lm = #cfe2ff, A2-looped-diffusion = #b6d7a8, A3-flow = #d9d2e9, B-looped-lm = #ffe599, C-recursive-reasoners = #f4cccc, D-theory = #d0e0e3, E-halting-latent = #fce5cd, no note = #eeeeee.
