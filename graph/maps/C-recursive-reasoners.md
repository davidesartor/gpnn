# C-recursive-reasoners: relation map

21 notes in this cluster; 21 have at least one relation edge and are shown. 12 papers from other clusters (or without a note) that connect to it are also shown, coloured by their cluster. 55 edges drawn (22 stated, 33 reviewer-inferred; 37 within the cluster).

Arrows point from the later paper to the earlier one it relates to (citing → cited). **Solid** = relation stated in a snippet/README/abstract (not a verified citation); **dashed** = reviewer-inferred. Unlabelled arrows are loose relations ("related", "parallel", "consistent with"). No arrow comes from a parsed reference list (none exist, see ../README.md).

```mermaid
flowchart LR
  n_2510_04871["TRM<br/>2510.04871"]:::c_C_recursive_reasoners
  n_2605_21488["Equilibrium Reasoners<br/>2605.21488"]:::c_C_recursive_reasoners
  n_2610_09759["Unrolled Flow Models<br/>2610.09759"]:::c_C_recursive_reasoners
  n_2506_21734["HRM<br/>2506.21734"]:::c_C_recursive_reasoners
  n_2605_19943["PTRM<br/>2605.19943"]:::c_C_recursive_reasoners
  n_2507_12549["Serial Scaling Hyp.<br/>2507.12549"]:::c_C_recursive_reasoners
  n_2601_10679["HRM guessing<br/>2601.10679"]:::c_C_recursive_reasoners
  n_2606_18206["FPRM<br/>2606.18206"]:::c_C_recursive_reasoners
  n_2510_00355["HRM perspectives<br/>2510.00355"]:::c_C_recursive_reasoners
  n_2603_22871["HRM dyn. systems<br/>2603.22871"]:::c_C_recursive_reasoners
  n_2512_11847["TRM on ARC analysis<br/>2512.11847"]:::c_C_recursive_reasoners
  n_2604_21999["UT need memory<br/>2604.21999"]:::c_C_recursive_reasoners
  n_arcprize_hrm_analysis["ARC Prize HRM analysis<br/>2025"]:::c_C_recursive_reasoners
  n_iclr26_trm_attractor_landscape["TRM attractors<br/>2026"]:::c_C_recursive_reasoners
  n_2604_18839["DRM<br/>2604.18839"]:::c_C_recursive_reasoners
  n_2605_12466["Solve the Loop<br/>2605.12466"]:::c_C_recursive_reasoners
  n_2605_19376["GRAM<br/>2605.19376"]:::c_C_recursive_reasoners
  n_2607_10128["Energy-guided RM<br/>2607.10128"]:::c_C_recursive_reasoners
  n_2609_39967["Limits of RRMs<br/>2609.39967"]:::c_C_recursive_reasoners
  n_2511_02886["TRM test-time adapt<br/>2511.02886"]:::c_C_recursive_reasoners
  n_2511_08653["CGAR<br/>2511.08653"]:::c_C_recursive_reasoners
  n_2609_11801["Looped Flows<br/>2609.11801"]:::c_A2_looped_diffusion
  n_2606_29150["FRM<br/>2606.29150"]:::c_A2_looped_diffusion
  n_liu2025_perfect_diffusion_tc0["Perfect diffusion TC0<br/>2025"]:::c_D_theory
  n_2502_09622["DLM theory (Feng)<br/>2502.09622"]:::c_A1_diffusion_lm
  n_2605_30757["CoT vs compressed loop<br/>2605.30757"]:::c_D_theory
  n_2503_03961["Log-depth TF<br/>2503.03961"]:::c_D_theory
  n_2505_12514["Superposition CoT<br/>2505.12514"]:::c_E_halting_latent
  n_2605_11125["S-FLM<br/>2605.11125"]:::c_A3_flow
  n_2610_19628["SC for deep seq. reasoning<br/>2610.19628"]:::c_A3_flow
  n_2512_25014["DLM optimal parallel<br/>2512.25014"]:::c_A2_looped_diffusion
  n_2610_09416["Efficient FLM reasoning<br/>2610.09416"]:::c_A3_flow
  n_2607_13031["Seriality gap video<br/>2607.13031"]:::c_D_theory
  n_2507_12549 -.-> n_2502_09622
  n_2507_12549 -->|builds on| n_liu2025_perfect_diffusion_tc0
  n_2510_00355 -->|contradicts| n_2506_21734
  n_2510_04871 -->|extends| n_2506_21734
  n_2510_04871 --> n_arcprize_hrm_analysis
  n_2511_02886 -->|builds on| n_2510_04871
  n_2511_08653 -->|builds on| n_2510_04871
  n_2512_11847 -->|contradicts| n_2510_04871
  n_2512_11847 -.-> n_arcprize_hrm_analysis
  n_2512_25014 -.->|contradicts| n_2507_12549
  n_2601_10679 -->|contradicts| n_2506_21734
  n_2601_10679 --> n_2510_00355
  n_2603_22871 -->|extends| n_2506_21734
  n_2603_22871 -->|extends| n_2510_04871
  n_2604_18839 -->|builds on| n_2510_04871
  n_2604_21999 -->|compares| n_2506_21734
  n_2604_21999 -->|compares| n_2510_04871
  n_2605_12466 -.-> n_2605_21488
  n_2605_12466 -.-> n_2606_18206
  n_2605_19376 -->|builds on| n_2510_04871
  n_2605_19376 -.-> n_2605_19943
  n_2605_19943 -->|builds on| n_2510_04871
  n_2605_19943 -.-> n_2601_10679
  n_2605_19943 -.-> n_2605_21488
  n_2605_19943 -.->|builds on| n_iclr26_trm_attractor_landscape
  n_2605_21488 -->|builds on| n_2506_21734
  n_2605_21488 -->|builds on| n_2510_04871
  n_2605_21488 -.-> n_2601_10679
  n_2605_21488 -.-> n_2603_22871
  n_2605_21488 -.-> n_2606_18206
  n_2605_21488 -.->|builds on| n_iclr26_trm_attractor_landscape
  n_2605_30757 -.-> n_2604_21999
  n_2606_18206 -->|builds on| n_2510_04871
  n_2606_18206 -.-> n_2603_22871
  n_2606_29150 -.-> n_2510_00355
  n_2606_29150 -->|compares| n_2605_21488
  n_2607_10128 -.-> n_2605_19943
  n_2607_10128 -.-> n_2605_21488
  n_2607_13031 -.->|extends| n_2507_12549
  n_2609_11801 -.-> n_2510_00355
  n_2609_11801 -->|builds on| n_2510_04871
  n_2609_11801 -.->|compares| n_2604_18839
  n_2609_39967 -.-> n_2512_11847
  n_2609_39967 -.-> n_2606_18206
  n_2610_09416 -.-> n_2610_09759
  n_2610_09759 -.-> n_2503_03961
  n_2610_09759 -.-> n_2505_12514
  n_2610_09759 -.->|contradicts| n_2507_12549
  n_2610_09759 -.-> n_2605_11125
  n_2610_09759 -.-> n_2606_29150
  n_2610_09759 -.-> n_2609_11801
  n_2610_09759 -.-> n_liu2025_perfect_diffusion_tc0
  n_2610_19628 -.-> n_2610_09759
  n_arcprize_hrm_analysis -->|contradicts| n_2506_21734
  n_iclr26_trm_attractor_landscape -.-> n_2601_10679
  classDef c_A1_diffusion_lm fill:#cfe2ff,stroke:#3d6bb3,color:#111
  classDef c_A2_looped_diffusion fill:#b6d7a8,stroke:#4c8a2e,color:#111
  classDef c_A3_flow fill:#d9d2e9,stroke:#674ea7,color:#111
  classDef c_C_recursive_reasoners fill:#f4cccc,stroke:#a61c00,color:#111
  classDef c_D_theory fill:#d0e0e3,stroke:#45818e,color:#111
  classDef c_E_halting_latent fill:#fce5cd,stroke:#b45f06,color:#111
```

Colour key: A1-diffusion-lm = #cfe2ff, A2-looped-diffusion = #b6d7a8, A3-flow = #d9d2e9, B-looped-lm = #ffe599, C-recursive-reasoners = #f4cccc, D-theory = #d0e0e3, E-halting-latent = #fce5cd, no note = #eeeeee.
