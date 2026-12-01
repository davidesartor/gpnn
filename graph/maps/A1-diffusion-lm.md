# A1-diffusion-lm: relation map

30 notes in this cluster; 30 have at least one relation edge and are shown. 10 papers from other clusters (or without a note) that connect to it are also shown, coloured by their cluster. 55 edges drawn (19 stated, 36 reviewer-inferred; 45 within the cluster).

Arrows point from the later paper to the earlier one it relates to (citing → cited). **Solid** = relation stated in a snippet/README/abstract (not a verified citation); **dashed** = reviewer-inferred. Unlabelled arrows are loose relations ("related", "parallel", "consistent with"). No arrow comes from a parsed reference list (none exist, see ../README.md).

```mermaid
flowchart LR
  n_2406_07524["MDLM<br/>2406.07524"]:::c_A1_diffusion_lm
  n_2502_09992["LLaDA<br/>2502.09992"]:::c_A1_diffusion_lm
  n_2506_10892["Duo<br/>2506.10892"]:::c_A1_diffusion_lm
  n_2503_09573["Block Diffusion<br/>2503.09573"]:::c_A1_diffusion_lm
  n_2602_15014["Beyond masked DLM<br/>2602.15014"]:::c_A1_diffusion_lm
  n_2502_09622["DLM theory (Feng)<br/>2502.09622"]:::c_A1_diffusion_lm
  n_2410_18514["MDM scaling (Nie)<br/>2410.18514"]:::c_A1_diffusion_lm
  n_2507_15857["Diffusion data-constrained<br/>2507.15857"]:::c_A1_diffusion_lm
  n_2510_06303["SDAR<br/>2510.06303"]:::c_A1_diffusion_lm
  n_2510_13117["MDLM reasoning (Svete)<br/>2510.13117"]:::c_A1_diffusion_lm
  n_2512_15745["LLaDA2.0<br/>2512.15745"]:::c_A1_diffusion_lm
  n_2608_00146["DiffusionGemma<br/>2608.00146"]:::c_A1_diffusion_lm
  n_2211_15089["CDCD<br/>2211.15089"]:::c_A1_diffusion_lm
  n_2406_04329["MD4<br/>2406.04329"]:::c_A1_diffusion_lm
  n_2506_01928["Eso-LM<br/>2506.01928"]:::c_A1_diffusion_lm
  n_2508_02193["Seed Diffusion<br/>2508.02193"]:::c_A1_diffusion_lm
  n_2512_10858["Discrete DLM scaling<br/>2512.10858"]:::c_A1_diffusion_lm
  n_2602_23225["DLM parallel decoding<br/>2602.23225"]:::c_A1_diffusion_lm
  n_gemini_diffusion["Gemini Diffusion<br/>2025"]:::c_A1_diffusion_lm
  n_2310_16834["SEDD<br/>2310.16834"]:::c_A1_diffusion_lm
  n_2502_06768["Token ordering MDM<br/>2502.06768"]:::c_A1_diffusion_lm
  n_2506_17298["Mercury<br/>2506.17298"]:::c_A1_diffusion_lm
  n_2508_15487["Dream 7B<br/>2508.15487"]:::c_A1_diffusion_lm
  n_2602_21185["Duo II<br/>2602.21185"]:::c_A1_diffusion_lm
  n_2604_26985["SCMDM<br/>2604.26985"]:::c_A1_diffusion_lm
  n_2609_33947["Simple DLM few-step<br/>2609.33947"]:::c_A1_diffusion_lm
  n_icml2026_khalil_inference_frontiers["Khalil and Kundu<br/>2026"]:::c_A1_diffusion_lm
  n_2511_03276["DLM super data learners<br/>2511.03276"]:::c_A1_diffusion_lm
  n_2603_22075["AR vs MDM controlled<br/>2603.22075"]:::c_A1_diffusion_lm
  n_2607_05722["Nemotron Diffusion<br/>2607.05722"]:::c_A1_diffusion_lm
  n_2602_16813["FLM / FMLM<br/>2602.16813"]:::c_A3_flow
  n_2507_12549["Serial Scaling Hyp.<br/>2507.12549"]:::c_C_recursive_reasoners
  n_2610_30066["Looped UDLM<br/>2610.30066"]:::c_A2_looped_diffusion
  n_liu2025_perfect_diffusion_tc0["Perfect diffusion TC0<br/>2025"]:::c_D_theory
  n_2505_18948["Padding expressivity<br/>2505.18948"]:::c_D_theory
  n_2512_25014["DLM optimal parallel<br/>2512.25014"]:::c_A2_looped_diffusion
  n_2604_11748["LangFlow<br/>2604.11748"]:::c_A3_flow
  n_2305_08379["2305.08379<br/>2305.08379"]:::c_none
  n_2510_04071["2510.04071<br/>2510.04071"]:::c_none
  n_2510_09544["2510.09544<br/>2510.09544"]:::c_none
  n_2305_08379 -.->|builds on| n_2211_15089
  n_2406_04329 -.->|builds on| n_2310_16834
  n_2406_04329 -.-> n_2406_07524
  n_2406_07524 -->|compares| n_2310_16834
  n_2502_09622 -.-> n_2502_09992
  n_2502_09992 -.->|builds on| n_2406_04329
  n_2502_09992 -.->|builds on| n_2406_07524
  n_2502_09992 -.->|builds on| n_2410_18514
  n_2503_09573 -->|builds on| n_2406_07524
  n_2506_01928 -.->|builds on| n_2406_07524
  n_2506_01928 -.-> n_2503_09573
  n_2506_10892 -.->|builds on| n_2406_07524
  n_2506_17298 --> n_gemini_diffusion
  n_2507_12549 -.-> n_2502_09622
  n_2507_15857 --> n_2410_18514
  n_2508_02193 -.->|builds on| n_2503_09573
  n_2508_02193 -->|compares| n_2506_17298
  n_2508_02193 -->|compares| n_gemini_diffusion
  n_2508_15487 -.->|compares| n_2502_09992
  n_2510_04071 -->|contradicts| n_2507_15857
  n_2510_06303 --> n_2410_18514
  n_2510_06303 -.->|builds on| n_2503_09573
  n_2510_13117 -.-> n_2502_09622
  n_2510_13117 -->|builds on| n_2505_18948
  n_2510_13117 -.->|contradicts| n_liu2025_perfect_diffusion_tc0
  n_2511_03276 -.-> n_2507_15857
  n_2512_10858 -.->|contradicts| n_2406_07524
  n_2512_10858 -.->|contradicts| n_2502_09992
  n_2512_15745 -.->|builds on| n_2502_09992
  n_2512_15745 -.->|builds on| n_2503_09573
  n_2512_15745 -.-> n_2510_06303
  n_2512_25014 --> n_2502_09622
  n_2602_15014 -->|extends| n_2406_07524
  n_2602_15014 -.->|compares| n_2410_18514
  n_2602_15014 -->|compares| n_2506_01928
  n_2602_15014 -->|extends| n_2506_10892
  n_2602_15014 -.-> n_2512_10858
  n_2602_15014 -->|extends| n_2602_21185
  n_2602_16813 -->|builds on| n_2506_10892
  n_2602_21185 -->|extends| n_2506_10892
  n_2602_23225 -.-> n_2502_09622
  n_2602_23225 --> n_2510_09544
  n_2603_22075 -.-> n_2507_15857
  n_2604_11748 -.-> n_2211_15089
  n_2604_26985 -.->|builds on| n_2211_15089
  n_2604_26985 -.->|builds on| n_2510_13117
  n_2607_05722 -.-> n_2510_06303
  n_2608_00146 -.->|builds on| n_2503_09573
  n_2608_00146 -.->|builds on| n_2506_10892
  n_2608_00146 -.-> n_2512_15745
  n_2608_00146 -->|extends| n_gemini_diffusion
  n_2609_33947 -.->|contradicts| n_2506_10892
  n_2610_30066 -.->|builds on| n_2506_10892
  n_icml2026_khalil_inference_frontiers -.-> n_2502_06768
  n_icml2026_khalil_inference_frontiers -->|compares| n_2508_15487
  classDef c_A1_diffusion_lm fill:#cfe2ff,stroke:#3d6bb3,color:#111
  classDef c_A2_looped_diffusion fill:#b6d7a8,stroke:#4c8a2e,color:#111
  classDef c_A3_flow fill:#d9d2e9,stroke:#674ea7,color:#111
  classDef c_C_recursive_reasoners fill:#f4cccc,stroke:#a61c00,color:#111
  classDef c_D_theory fill:#d0e0e3,stroke:#45818e,color:#111
  classDef c_none fill:#eeeeee,stroke:#888888,color:#111
```

**Cross-cluster neighbours left out to stay within 40 nodes:** `2601.15593`, `2606.23567`, `2611.02666`

Colour key: A1-diffusion-lm = #cfe2ff, A2-looped-diffusion = #b6d7a8, A3-flow = #d9d2e9, B-looped-lm = #ffe599, C-recursive-reasoners = #f4cccc, D-theory = #d0e0e3, E-halting-latent = #fce5cd, no note = #eeeeee.
