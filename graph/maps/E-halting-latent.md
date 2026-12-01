# E-halting-latent: relation map

13 notes in this cluster; 13 have at least one relation edge and are shown. 6 papers from other clusters (or without a note) that connect to it are also shown, coloured by their cluster. 18 edges drawn (4 stated, 14 reviewer-inferred; 11 within the cluster).

Arrows point from the later paper to the earlier one it relates to (citing → cited). **Solid** = relation stated in a snippet/README/abstract (not a verified citation); **dashed** = reviewer-inferred. Unlabelled arrows are loose relations ("related", "parallel", "consistent with"). No arrow comes from a parsed reference list (none exist, see ../README.md).

```mermaid
flowchart LR
  n_2505_12514["Superposition CoT<br/>2505.12514"]:::c_E_halting_latent
  n_2107_05407["PonderNet<br/>2107.05407"]:::c_E_halting_latent
  n_2207_07061["CALM<br/>2207.07061"]:::c_E_halting_latent
  n_2412_06769["Coconut<br/>2412.06769"]:::c_E_halting_latent
  n_1603_08983["ACT<br/>1603.08983"]:::c_E_halting_latent
  n_2505_20674["PonderLM<br/>2505.20674"]:::c_E_halting_latent
  n_2511_21581["Adaptive latent RL<br/>2511.21581"]:::c_E_halting_latent
  n_2603_01914["AdaPonderLM<br/>2603.01914"]:::c_E_halting_latent
  n_2603_02023["PonderLM-3<br/>2603.02023"]:::c_E_halting_latent
  n_deebert_acl2020["DeeBERT<br/>2020"]:::c_E_halting_latent
  n_elbayad2020_depth_adaptive["Depth-Adaptive TF<br/>2019"]:::c_E_halting_latent
  n_2404_02258["Mixture-of-Depths<br/>2404.02258"]:::c_E_halting_latent
  n_2509_23365["Superposition dynamics<br/>2509.23365"]:::c_E_halting_latent
  n_2507_10524["MoR<br/>2507.10524"]:::c_B_looped_lm
  n_2610_09759["Unrolled Flow Models<br/>2610.09759"]:::c_C_recursive_reasoners
  n_2509_25239["CoT vs latent thought<br/>2509.25239"]:::c_D_theory
  n_2610_04198["ALoDLM<br/>2610.04198"]:::c_A2_looped_diffusion
  n_1807_03819["Universal Transformer<br/>1807.03819"]:::c_B_looped_lm
  n_2505_23648["CoT2<br/>2505.23648"]:::c_D_theory
  n_1807_03819 -->|builds on| n_1603_08983
  n_2107_05407 -.->|builds on| n_1603_08983
  n_2207_07061 -.-> n_deebert_acl2020
  n_2207_07061 -.-> n_elbayad2020_depth_adaptive
  n_2505_12514 -->|builds on| n_2412_06769
  n_2505_23648 -.-> n_2505_12514
  n_2507_10524 -->|builds on| n_2207_07061
  n_2507_10524 -.->|builds on| n_2404_02258
  n_2509_23365 -->|extends| n_2505_12514
  n_2509_25239 -.->|builds on| n_2412_06769
  n_2511_21581 -.->|builds on| n_2107_05407
  n_2511_21581 -.->|builds on| n_2412_06769
  n_2603_01914 -.-> n_2505_20674
  n_2603_01914 -.-> n_2603_02023
  n_2603_02023 -.->|extends| n_2505_20674
  n_2610_04198 -.-> n_2107_05407
  n_2610_09759 -.-> n_2505_12514
  n_deebert_acl2020 -.-> n_elbayad2020_depth_adaptive
  classDef c_A2_looped_diffusion fill:#b6d7a8,stroke:#4c8a2e,color:#111
  classDef c_B_looped_lm fill:#ffe599,stroke:#b38f00,color:#111
  classDef c_C_recursive_reasoners fill:#f4cccc,stroke:#a61c00,color:#111
  classDef c_D_theory fill:#d0e0e3,stroke:#45818e,color:#111
  classDef c_E_halting_latent fill:#fce5cd,stroke:#b45f06,color:#111
```

Colour key: A1-diffusion-lm = #cfe2ff, A2-looped-diffusion = #b6d7a8, A3-flow = #d9d2e9, B-looped-lm = #ffe599, C-recursive-reasoners = #f4cccc, D-theory = #d0e0e3, E-halting-latent = #fce5cd, no note = #eeeeee.
