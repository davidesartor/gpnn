# B-looped-lm: relation map

30 notes in this cluster; 29 have at least one relation edge and are shown. 5 papers from other clusters (or without a note) that connect to it are also shown, coloured by their cluster. 49 edges drawn (21 stated, 28 reviewer-inferred; 43 within the cluster).

Arrows point from the later paper to the earlier one it relates to (citing → cited). **Solid** = relation stated in a snippet/README/abstract (not a verified citation); **dashed** = reviewer-inferred. Unlabelled arrows are loose relations ("related", "parallel", "consistent with"). No arrow comes from a parsed reference list (none exist, see ../README.md).

```mermaid
flowchart LR
  n_2502_05171["Huginn<br/>2502.05171"]:::c_B_looped_lm
  n_2510_25741["Ouro<br/>2510.25741"]:::c_B_looped_lm
  n_2607_16051["Loop the Loopies<br/>2607.16051"]:::c_B_looped_lm
  n_2610_06833["Looped Done Right II<br/>2610.06833"]:::c_B_looped_lm
  n_2610_23036["Looped Done Right I<br/>2610.23036"]:::c_B_looped_lm
  n_1807_03819["Universal Transformer<br/>1807.03819"]:::c_B_looped_lm
  n_2507_10524["MoR<br/>2507.10524"]:::c_B_looped_lm
  n_2511_07384["Retrofitted recurrence<br/>2511.07384"]:::c_B_looped_lm
  n_2604_12946["Parcae<br/>2604.12946"]:::c_B_looped_lm
  n_2605_26733["STARS<br/>2605.26733"]:::c_B_looped_lm
  n_2502_17416["Latent thoughts (Saunshi)<br/>2502.17416"]:::c_B_looped_lm
  n_2604_11791["Looped LM mech. analysis<br/>2604.11791"]:::c_B_looped_lm
  n_2604_21106["Iso-depth scaling<br/>2604.21106"]:::c_B_looped_lm
  n_2605_07721["MELT<br/>2605.07721"]:::c_B_looped_lm
  n_2605_09165["Sparse looped LM<br/>2605.09165"]:::c_B_looped_lm
  n_2610_00673["Closing the Loop<br/>2610.00673"]:::c_B_looped_lm
  n_2610_25004["UpLoop (gated)<br/>2610.25004"]:::c_B_looped_lm
  n_2610_42030["No Free Loop<br/>2610.42030"]:::c_B_looped_lm
  n_2311_12424["Looped TF learn algos<br/>2311.12424"]:::c_B_looped_lm
  n_2410_20672["Relaxed Recursive TF<br/>2410.20672"]:::c_B_looped_lm
  n_2606_04438["LoopMoE<br/>2606.04438"]:::c_B_looped_lm
  n_2608_18222["Think Shallow Solve Deep<br/>2608.18222"]:::c_B_looped_lm
  n_2301_13196["Looped TF = computers<br/>2301.13196"]:::c_B_looped_lm
  n_2409_15647["Looped TF length gen.<br/>2409.15647"]:::c_B_looped_lm
  n_2507_02199["Decoding Huginn<br/>2507.02199"]:::c_B_looped_lm
  n_2604_21254["Hyperloop TF<br/>2604.21254"]:::c_B_looped_lm
  n_2605_18797["Fully looped TF<br/>2605.18797"]:::c_B_looped_lm
  n_2608_11233["Retrofit recurrent depth<br/>2608.11233"]:::c_B_looped_lm
  n_2610_41720["UpLoop (upcycling)<br/>2610.41720"]:::c_B_looped_lm
  n_2605_26106["LoopMDM<br/>2605.26106"]:::c_A2_looped_diffusion
  n_2207_07061["CALM<br/>2207.07061"]:::c_E_halting_latent
  n_2505_19245["CoT or Loop?<br/>2505.19245"]:::c_D_theory
  n_1603_08983["ACT<br/>1603.08983"]:::c_E_halting_latent
  n_2404_02258["Mixture-of-Depths<br/>2404.02258"]:::c_E_halting_latent
  n_1807_03819 -->|builds on| n_1603_08983
  n_2311_12424 -.->|builds on| n_2301_13196
  n_2409_15647 -.->|builds on| n_2311_12424
  n_2502_05171 -.->|builds on| n_1807_03819
  n_2502_17416 -.-> n_2502_05171
  n_2505_19245 -.->|contradicts| n_2502_17416
  n_2507_02199 --> n_2502_05171
  n_2507_10524 -.->|builds on| n_1807_03819
  n_2507_10524 -->|builds on| n_2207_07061
  n_2507_10524 -.->|builds on| n_2404_02258
  n_2507_10524 -.->|builds on| n_2410_20672
  n_2510_25741 -.->|builds on| n_1807_03819
  n_2510_25741 -.-> n_2502_17416
  n_2511_07384 -.-> n_2410_20672
  n_2511_07384 -->|builds on| n_2502_05171
  n_2604_11791 -.-> n_2605_26733
  n_2604_12946 -.->|builds on| n_2502_05171
  n_2604_12946 --> n_2604_21106
  n_2604_21106 --> n_2604_21254
  n_2605_07721 -->|extends| n_2510_25741
  n_2605_07721 -.-> n_2604_12946
  n_2605_09165 -.-> n_2606_04438
  n_2605_18797 -.-> n_2604_12946
  n_2605_26106 -->|extends| n_2502_05171
  n_2605_26106 -->|extends| n_2510_25741
  n_2605_26733 -->|extends| n_2510_25741
  n_2606_04438 -.-> n_2607_16051
  n_2607_16051 -->|compares| n_2502_05171
  n_2607_16051 -->|compares| n_2510_25741
  n_2607_16051 -.-> n_2605_09165
  n_2608_11233 -->|extends| n_2511_07384
  n_2608_18222 -.-> n_2604_11791
  n_2608_18222 -.-> n_2605_26733
  n_2610_00673 -->|extends| n_2510_25741
  n_2610_00673 --> n_2610_25004
  n_2610_06833 --> n_2502_05171
  n_2610_06833 -.-> n_2604_11791
  n_2610_06833 -.-> n_2605_07721
  n_2610_06833 --> n_2605_26733
  n_2610_06833 --> n_2610_23036
  n_2610_23036 -->|builds on| n_2502_05171
  n_2610_23036 -->|extends| n_2510_25741
  n_2610_23036 -.-> n_2605_09165
  n_2610_23036 -.->|contradicts| n_2610_00673
  n_2610_25004 -->|builds on| n_2607_16051
  n_2610_41720 -.-> n_2510_25741
  n_2610_42030 -.->|contradicts| n_2511_07384
  n_2610_42030 -.-> n_2604_21106
  n_2610_42030 -.->|contradicts| n_2610_25004
  classDef c_A2_looped_diffusion fill:#b6d7a8,stroke:#4c8a2e,color:#111
  classDef c_B_looped_lm fill:#ffe599,stroke:#b38f00,color:#111
  classDef c_D_theory fill:#d0e0e3,stroke:#45818e,color:#111
  classDef c_E_halting_latent fill:#fce5cd,stroke:#b45f06,color:#111
```

**Isolated (no relation edges, not drawn):** `2605.20670` LT2

Colour key: A1-diffusion-lm = #cfe2ff, A2-looped-diffusion = #b6d7a8, A3-flow = #d9d2e9, B-looped-lm = #ffe599, C-recursive-reasoners = #f4cccc, D-theory = #d0e0e3, E-halting-latent = #fce5cd, no note = #eeeeee.
