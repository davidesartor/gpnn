# A2-looped-diffusion: relation map

20 notes in this cluster; 20 have at least one relation edge and are shown. 18 papers from other clusters (or without a note) that connect to it are also shown, coloured by their cluster. 47 edges drawn (14 stated, 33 reviewer-inferred; 26 within the cluster).

Arrows point from the later paper to the earlier one it relates to (citing → cited). **Solid** = relation stated in a snippet/README/abstract (not a verified citation); **dashed** = reviewer-inferred. Unlabelled arrows are loose relations ("related", "parallel", "consistent with"). No arrow comes from a parsed reference list (none exist, see ../README.md).

```mermaid
flowchart LR
  n_2606_29150["FRM<br/>2606.29150"]:::c_A2_looped_diffusion
  n_2607_00714["SC-FMLM (FMLM*)<br/>2607.00714"]:::c_A2_looped_diffusion
  n_2609_11801["Looped Flows<br/>2609.11801"]:::c_A2_looped_diffusion
  n_2605_26106["LoopMDM<br/>2605.26106"]:::c_A2_looped_diffusion
  n_2208_04202["Analog Bits / self-cond.<br/>2208.04202"]:::c_A2_looped_diffusion
  n_2212_11972["RIN<br/>2212.11972"]:::c_A2_looped_diffusion
  n_2510_19304["Loopholing<br/>2510.19304"]:::c_A2_looped_diffusion
  n_2610_04198["ALoDLM<br/>2610.04198"]:::c_A2_looped_diffusion
  n_2603_01331["MetaState<br/>2603.01331"]:::c_A2_looped_diffusion
  n_2610_30066["Looped UDLM<br/>2610.30066"]:::c_A2_looped_diffusion
  n_2611_32416["CSRR<br/>2611.32416"]:::c_A2_looped_diffusion
  n_2210_12867["DEQ-DDIM<br/>2210.12867"]:::c_A2_looped_diffusion
  n_2512_25014["DLM optimal parallel<br/>2512.25014"]:::c_A2_looped_diffusion
  n_2605_31215["FP-MGM / CoFRe<br/>2605.31215"]:::c_A2_looped_diffusion
  n_2609_40305["Looped-DiT<br/>2609.40305"]:::c_A2_looped_diffusion
  n_2610_05538["LiFT<br/>2610.05538"]:::c_A2_looped_diffusion
  n_2610_30068["Loopholing All the Way<br/>2610.30068"]:::c_A2_looped_diffusion
  n_2611_26275["dLoop<br/>2611.26275"]:::c_A2_looped_diffusion
  n_2606_08357["FReDA<br/>2606.08357"]:::c_A2_looped_diffusion
  n_2606_18022["R-MDM<br/>2606.18022"]:::c_A2_looped_diffusion
  n_2610_09759["Unrolled Flow Models<br/>2610.09759"]:::c_C_recursive_reasoners
  n_2510_00355["HRM perspectives<br/>2510.00355"]:::c_C_recursive_reasoners
  n_2610_19628["SC for deep seq. reasoning<br/>2610.19628"]:::c_A3_flow
  n_2602_16813["FLM / FMLM<br/>2602.16813"]:::c_A3_flow
  n_2510_04871["TRM<br/>2510.04871"]:::c_C_recursive_reasoners
  n_2605_21488["Equilibrium Reasoners<br/>2605.21488"]:::c_C_recursive_reasoners
  n_2502_05171["Huginn<br/>2502.05171"]:::c_B_looped_lm
  n_2510_25741["Ouro<br/>2510.25741"]:::c_B_looped_lm
  n_2506_10892["Duo<br/>2506.10892"]:::c_A1_diffusion_lm
  n_2407_15595["Discrete Flow Matching<br/>2407.15595"]:::c_A3_flow
  n_2502_09622["DLM theory (Feng)<br/>2502.09622"]:::c_A1_diffusion_lm
  n_2507_12549["Serial Scaling Hyp.<br/>2507.12549"]:::c_C_recursive_reasoners
  n_2107_05407["PonderNet<br/>2107.05407"]:::c_E_halting_latent
  n_2608_22244["Untied self-cond.<br/>2608.22244"]:::c_A3_flow
  n_2604_18839["DRM<br/>2604.18839"]:::c_C_recursive_reasoners
  n_2605_10938["ELF<br/>2605.10938"]:::c_A3_flow
  n_2401_08639["2401.08639<br/>2401.08639"]:::c_none
  n_2609_16372["2609.16372<br/>2609.16372"]:::c_none
  n_2212_11972 -.->|builds on| n_2208_04202
  n_2401_08639 -->|extends| n_2210_12867
  n_2510_19304 -->|builds on| n_2208_04202
  n_2510_19304 -.->|builds on| n_2212_11972
  n_2512_25014 --> n_2502_09622
  n_2512_25014 -.->|contradicts| n_2507_12549
  n_2603_01331 -.-> n_2510_19304
  n_2605_26106 -->|extends| n_2502_05171
  n_2605_26106 -->|extends| n_2510_25741
  n_2605_31215 -.->|builds on| n_2210_12867
  n_2605_31215 -.-> n_2212_11972
  n_2606_08357 -.-> n_2606_29150
  n_2606_18022 -->|compares| n_2605_26106
  n_2606_29150 -.->|builds on| n_2208_04202
  n_2606_29150 -.-> n_2510_00355
  n_2606_29150 -->|compares| n_2605_21488
  n_2606_29150 -.-> n_2607_00714
  n_2607_00714 -.->|builds on| n_2208_04202
  n_2607_00714 -.->|compares| n_2407_15595
  n_2607_00714 -->|extends| n_2602_16813
  n_2607_00714 -->|builds on| n_2605_10938
  n_2608_22244 -.-> n_2607_00714
  n_2609_11801 -.->|builds on| n_2212_11972
  n_2609_11801 -.-> n_2510_00355
  n_2609_11801 -->|builds on| n_2510_04871
  n_2609_11801 -.->|compares| n_2604_18839
  n_2609_11801 -.-> n_2606_29150
  n_2609_16372 -->|builds on| n_2603_01331
  n_2609_40305 -.-> n_2610_04198
  n_2609_40305 -.-> n_2610_05538
  n_2610_04198 -.-> n_2107_05407
  n_2610_04198 -.->|compares| n_2605_26106
  n_2610_04198 -.->|compares| n_2610_30066
  n_2610_05538 -.-> n_2609_11801
  n_2610_09759 -.-> n_2606_29150
  n_2610_09759 -.-> n_2609_11801
  n_2610_19628 -.-> n_2606_29150
  n_2610_19628 -.-> n_2607_00714
  n_2610_30066 -.->|builds on| n_2506_10892
  n_2610_30066 -->|compares| n_2605_26106
  n_2610_30068 -->|builds on| n_2208_04202
  n_2610_30068 -->|extends| n_2510_19304
  n_2611_26275 -.-> n_2605_26106
  n_2611_26275 -.-> n_2610_04198
  n_2611_32416 -.->|builds on| n_2212_11972
  n_2611_32416 -.-> n_2510_19304
  n_2611_32416 -.-> n_2603_01331
  classDef c_A1_diffusion_lm fill:#cfe2ff,stroke:#3d6bb3,color:#111
  classDef c_A2_looped_diffusion fill:#b6d7a8,stroke:#4c8a2e,color:#111
  classDef c_A3_flow fill:#d9d2e9,stroke:#674ea7,color:#111
  classDef c_B_looped_lm fill:#ffe599,stroke:#b38f00,color:#111
  classDef c_C_recursive_reasoners fill:#f4cccc,stroke:#a61c00,color:#111
  classDef c_E_halting_latent fill:#fce5cd,stroke:#b45f06,color:#111
  classDef c_none fill:#eeeeee,stroke:#888888,color:#111
```

Colour key: A1-diffusion-lm = #cfe2ff, A2-looped-diffusion = #b6d7a8, A3-flow = #d9d2e9, B-looped-lm = #ffe599, C-recursive-reasoners = #f4cccc, D-theory = #d0e0e3, E-halting-latent = #fce5cd, no note = #eeeeee.
