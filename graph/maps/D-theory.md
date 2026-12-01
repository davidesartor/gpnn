# D-theory: relation map

13 notes in this cluster; 13 have at least one relation edge and are shown. 7 papers from other clusters (or without a note) that connect to it are also shown, coloured by their cluster. 23 edges drawn (4 stated, 19 reviewer-inferred; 13 within the cluster).

Arrows point from the later paper to the earlier one it relates to (citing → cited). **Solid** = relation stated in a snippet/README/abstract (not a verified citation); **dashed** = reviewer-inferred. Unlabelled arrows are loose relations ("related", "parallel", "consistent with"). No arrow comes from a parsed reference list (none exist, see ../README.md).

```mermaid
flowchart LR
  n_2310_07923["CoT expressivity<br/>2310.07923"]:::c_D_theory
  n_2509_25239["CoT vs latent thought<br/>2509.25239"]:::c_D_theory
  n_2605_30757["CoT vs compressed loop<br/>2605.30757"]:::c_D_theory
  n_2503_03961["Log-depth TF<br/>2503.03961"]:::c_D_theory
  n_2505_19245["CoT or Loop?<br/>2505.19245"]:::c_D_theory
  n_2610_25998["Internalize CoT looped<br/>2610.25998"]:::c_D_theory
  n_liu2025_perfect_diffusion_tc0["Perfect diffusion TC0<br/>2025"]:::c_D_theory
  n_2505_18948["Padding expressivity<br/>2505.18948"]:::c_D_theory
  n_2602_01148["Latent CoT limits<br/>2602.01148"]:::c_D_theory
  n_2505_23648["CoT2<br/>2505.23648"]:::c_D_theory
  n_2605_28600["Learn to internalize CoT<br/>2605.28600"]:::c_D_theory
  n_2607_13031["Seriality gap video<br/>2607.13031"]:::c_D_theory
  n_2611_13594["Graph search depth<br/>2611.13594"]:::c_D_theory
  n_2610_09759["Unrolled Flow Models<br/>2610.09759"]:::c_C_recursive_reasoners
  n_2507_12549["Serial Scaling Hyp.<br/>2507.12549"]:::c_C_recursive_reasoners
  n_2510_13117["MDLM reasoning (Svete)<br/>2510.13117"]:::c_A1_diffusion_lm
  n_2505_12514["Superposition CoT<br/>2505.12514"]:::c_E_halting_latent
  n_2412_06769["Coconut<br/>2412.06769"]:::c_E_halting_latent
  n_2502_17416["Latent thoughts (Saunshi)<br/>2502.17416"]:::c_B_looped_lm
  n_2604_21999["UT need memory<br/>2604.21999"]:::c_C_recursive_reasoners
  n_2503_03961 -.->|compares| n_2310_07923
  n_2505_18948 -->|extends| n_2503_03961
  n_2505_19245 -.->|compares| n_2310_07923
  n_2505_19245 -.->|contradicts| n_2502_17416
  n_2505_23648 -.-> n_2505_12514
  n_2507_12549 -->|builds on| n_liu2025_perfect_diffusion_tc0
  n_2509_25239 -.->|compares| n_2310_07923
  n_2509_25239 -.->|builds on| n_2412_06769
  n_2509_25239 -->|extends| n_2505_19245
  n_2510_13117 -->|builds on| n_2505_18948
  n_2510_13117 -.->|contradicts| n_liu2025_perfect_diffusion_tc0
  n_2602_01148 -.-> n_2509_25239
  n_2605_30757 -.->|compares| n_2310_07923
  n_2605_30757 -.->|extends| n_2509_25239
  n_2605_30757 -.-> n_2602_01148
  n_2605_30757 -.-> n_2604_21999
  n_2607_13031 -.->|extends| n_2507_12549
  n_2610_09759 -.-> n_2503_03961
  n_2610_09759 -.-> n_liu2025_perfect_diffusion_tc0
  n_2610_25998 -.->|compares| n_2310_07923
  n_2610_25998 -.-> n_2605_28600
  n_2610_25998 -.-> n_2605_30757
  n_2611_13594 -.-> n_2503_03961
  classDef c_A1_diffusion_lm fill:#cfe2ff,stroke:#3d6bb3,color:#111
  classDef c_B_looped_lm fill:#ffe599,stroke:#b38f00,color:#111
  classDef c_C_recursive_reasoners fill:#f4cccc,stroke:#a61c00,color:#111
  classDef c_D_theory fill:#d0e0e3,stroke:#45818e,color:#111
  classDef c_E_halting_latent fill:#fce5cd,stroke:#b45f06,color:#111
```

Colour key: A1-diffusion-lm = #cfe2ff, A2-looped-diffusion = #b6d7a8, A3-flow = #d9d2e9, B-looped-lm = #ffe599, C-recursive-reasoners = #f4cccc, D-theory = #d0e0e3, E-halting-latent = #fce5cd, no note = #eeeeee.
