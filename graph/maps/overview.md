# Overview: the 40 most-related-to papers across clusters

Top 40 nodes by `in_degree_all` (ties broken by stated in-degree, then total degree). 48 edges among them (23 stated, 25 reviewer-inferred). 2 of the 40 have no edge to another top-40 node and are not drawn: `gemini-diffusion`, `2211.15089`.

Arrows point from the later paper to the earlier one it relates to (citing → cited). **Solid** = relation stated in a snippet/README/abstract (not a verified citation); **dashed** = reviewer-inferred. Unlabelled arrows are loose relations ("related", "parallel", "consistent with"). No arrow comes from a parsed reference list (none exist, see ../README.md).

Colour key (node fill): A1-diffusion-lm = `#cfe2ff`, A2-looped-diffusion = `#b6d7a8`, A3-flow = `#d9d2e9`, B-looped-lm = `#ffe599`, C-recursive-reasoners = `#f4cccc`, D-theory = `#d0e0e3`, E-halting-latent = `#fce5cd`, no note = `#eeeeee`.

```mermaid
flowchart LR
  n_2510_04871["TRM<br/>2510.04871"]:::c_C_recursive_reasoners
  n_2602_16813["FLM / FMLM<br/>2602.16813"]:::c_A3_flow
  n_2502_05171["Huginn<br/>2502.05171"]:::c_B_looped_lm
  n_2506_21734["HRM<br/>2506.21734"]:::c_C_recursive_reasoners
  n_2510_25741["Ouro<br/>2510.25741"]:::c_B_looped_lm
  n_2406_07524["MDLM<br/>2406.07524"]:::c_A1_diffusion_lm
  n_2506_10892["Duo<br/>2506.10892"]:::c_A1_diffusion_lm
  n_2406_07507["Flow Map Matching<br/>2406.07507"]:::c_A3_flow
  n_2208_04202["Analog Bits / self-cond.<br/>2208.04202"]:::c_A2_looped_diffusion
  n_2209_15571["Stoch. Interpolants<br/>2209.15571"]:::c_A3_flow
  n_2503_09573["Block Diffusion<br/>2503.09573"]:::c_A1_diffusion_lm
  n_2310_07923["CoT expressivity<br/>2310.07923"]:::c_D_theory
  n_2605_26106["LoopMDM<br/>2605.26106"]:::c_A2_looped_diffusion
  n_2410_18514["MDM scaling (Nie)<br/>2410.18514"]:::c_A1_diffusion_lm
  n_2605_21488["Equilibrium Reasoners<br/>2605.21488"]:::c_C_recursive_reasoners
  n_2502_09622["DLM theory (Feng)<br/>2502.09622"]:::c_A1_diffusion_lm
  n_2606_29150["FRM<br/>2606.29150"]:::c_A2_looped_diffusion
  n_2502_09992["LLaDA<br/>2502.09992"]:::c_A1_diffusion_lm
  n_2210_02747["Flow Matching<br/>2210.02747"]:::c_A3_flow
  n_2212_11972["RIN<br/>2212.11972"]:::c_A2_looped_diffusion
  n_2209_03003["Rectified Flow<br/>2209.03003"]:::c_A3_flow
  n_2407_15595["Discrete Flow Matching<br/>2407.15595"]:::c_A3_flow
  n_2510_19304["Loopholing<br/>2510.19304"]:::c_A2_looped_diffusion
  n_2503_03961["Log-depth TF<br/>2503.03961"]:::c_D_theory
  n_2505_12514["Superposition CoT<br/>2505.12514"]:::c_E_halting_latent
  n_2507_15857["Diffusion data-constrained<br/>2507.15857"]:::c_A1_diffusion_lm
  n_2510_00355["HRM perspectives<br/>2510.00355"]:::c_C_recursive_reasoners
  n_2605_26733["STARS<br/>2605.26733"]:::c_B_looped_lm
  n_2402_04997["Discrete flows (Campbell)<br/>2402.04997"]:::c_A3_flow
  n_2412_06769["Coconut<br/>2412.06769"]:::c_E_halting_latent
  n_liu2025_perfect_diffusion_tc0["Perfect diffusion TC0<br/>2025"]:::c_D_theory
  n_2607_00714["SC-FMLM (FMLM*)<br/>2607.00714"]:::c_A2_looped_diffusion
  n_2507_12549["Serial Scaling Hyp.<br/>2507.12549"]:::c_C_recursive_reasoners
  n_2601_10679["HRM guessing<br/>2601.10679"]:::c_C_recursive_reasoners
  n_2606_18206["FPRM<br/>2606.18206"]:::c_C_recursive_reasoners
  n_1807_03819["Universal Transformer<br/>1807.03819"]:::c_B_looped_lm
  n_2602_12233["Categorical Flow Maps<br/>2602.12233"]:::c_A3_flow
  n_2605_10938["ELF<br/>2605.10938"]:::c_A3_flow
  n_2209_03003 -.-> n_2209_15571
  n_2209_03003 -.-> n_2210_02747
  n_2210_02747 -.-> n_2209_15571
  n_2212_11972 -.->|builds on| n_2208_04202
  n_2406_07507 -->|builds on| n_2209_15571
  n_2407_15595 -.->|extends| n_2210_02747
  n_2407_15595 -.-> n_2402_04997
  n_2502_05171 -.->|builds on| n_1807_03819
  n_2502_09622 -.-> n_2502_09992
  n_2502_09992 -.->|builds on| n_2406_07524
  n_2502_09992 -.->|builds on| n_2410_18514
  n_2503_03961 -.->|compares| n_2310_07923
  n_2503_09573 -->|builds on| n_2406_07524
  n_2505_12514 -->|builds on| n_2412_06769
  n_2506_10892 -.->|builds on| n_2406_07524
  n_2507_12549 -.-> n_2502_09622
  n_2507_12549 -->|builds on| n_liu2025_perfect_diffusion_tc0
  n_2507_15857 --> n_2410_18514
  n_2510_00355 -->|contradicts| n_2506_21734
  n_2510_04871 -->|extends| n_2506_21734
  n_2510_19304 -->|builds on| n_2208_04202
  n_2510_19304 -.->|builds on| n_2212_11972
  n_2510_25741 -.->|builds on| n_1807_03819
  n_2601_10679 -->|contradicts| n_2506_21734
  n_2601_10679 --> n_2510_00355
  n_2602_12233 -.->|builds on| n_2406_07507
  n_2602_12233 --> n_2602_16813
  n_2602_16813 -.->|builds on| n_2210_02747
  n_2602_16813 -->|compares| n_2402_04997
  n_2602_16813 -.->|builds on| n_2406_07507
  n_2602_16813 -->|compares| n_2407_15595
  n_2602_16813 -->|builds on| n_2506_10892
  n_2605_21488 -->|builds on| n_2506_21734
  n_2605_21488 -->|builds on| n_2510_04871
  n_2605_21488 -.-> n_2601_10679
  n_2605_21488 -.-> n_2606_18206
  n_2605_26106 -->|extends| n_2502_05171
  n_2605_26106 -->|extends| n_2510_25741
  n_2605_26733 -->|extends| n_2510_25741
  n_2606_18206 -->|builds on| n_2510_04871
  n_2606_29150 -.->|builds on| n_2208_04202
  n_2606_29150 -.-> n_2510_00355
  n_2606_29150 -->|compares| n_2605_21488
  n_2606_29150 -.-> n_2607_00714
  n_2607_00714 -.->|builds on| n_2208_04202
  n_2607_00714 -.->|compares| n_2407_15595
  n_2607_00714 -->|extends| n_2602_16813
  n_2607_00714 -->|builds on| n_2605_10938
  classDef c_A1_diffusion_lm fill:#cfe2ff,stroke:#3d6bb3,color:#111
  classDef c_A2_looped_diffusion fill:#b6d7a8,stroke:#4c8a2e,color:#111
  classDef c_A3_flow fill:#d9d2e9,stroke:#674ea7,color:#111
  classDef c_B_looped_lm fill:#ffe599,stroke:#b38f00,color:#111
  classDef c_C_recursive_reasoners fill:#f4cccc,stroke:#a61c00,color:#111
  classDef c_D_theory fill:#d0e0e3,stroke:#45818e,color:#111
  classDef c_E_halting_latent fill:#fce5cd,stroke:#b45f06,color:#111
```

Graphviz `dot` is not installed in this environment, so no overview.svg was rendered.
