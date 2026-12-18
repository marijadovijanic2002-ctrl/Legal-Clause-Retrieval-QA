# A2.3: izabrane CUAD kategorije (NACRT)

Generisano skriptom `implementacija/scripts/a2_select.py` iz `runs/paper2-doc-fixed/cuad_categories/effects.csv` (samostalni CUAD, opseg dokumenta, budžet B = 2500 znakova). Ne menjati ručno.

Efekat reranka = R_unique sa rerankom minus bez njega. Prosek je preko 10 ćelija (5 retrievera × fiksni prozori i `struct_a`). Pravilo izbora: najmanje 15 upita i, i za fiksne prozore i za `struct_a`, najmanje 3 od 5 retrievera sa značajnim efektom (Holm, p < 0,05) istog znaka kao prosek; od takvih po 3 sa najvećim padom i najvećim rastom.

Kolone „sig.“: broj retrievera (od 5) sa značajnim efektom istog znaka kao prosek; u zagradi broj značajnih suprotnog znaka, ako ih ima. ΔP: prosečan efekat na preciznost bez duplikata.

## Izabrane

| Kategorija | Upita | ΔR_unique (prosek) | ΔR fiksni | ΔR `struct_a` | sig. fiksni | sig. `struct_a` | ΔP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Minimum Commitment | 165 | -0.190 | -0.182 | -0.198 | 4 | 5 | -0.047 |
| Rofr/Rofo/Rofn | 85 | -0.167 | -0.138 | -0.196 | 3 | 4 | -0.053 |
| Post-Termination Services | 182 | -0.158 | -0.147 | -0.170 | 4 | 4 | -0.049 |
| Agreement Date | 470 | +0.283 | +0.291 | +0.274 | 5 | 5 | +0.002 |
| Governing Law | 437 | +0.292 | +0.338 | +0.246 | 5 | 5 | +0.026 |
| Effective Date | 390 | +0.336 | +0.369 | +0.303 | 5 | 5 | +0.008 |

## Sve kategorije (radi provere izbora)

„Uslov“ = ispunjava pravilo izbora.

| Kategorija | Upita | ΔR_unique (prosek) | ΔR fiksni | ΔR `struct_a` | sig. fiksni | sig. `struct_a` | ΔP  Uslov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Minimum Commitment | 165 | -0.190 | -0.182 | -0.198 | 4 | 5 | -0.047 | da |
| Rofr/Rofo/Rofn | 85 | -0.167 | -0.138 | -0.196 | 3 | 4 | -0.053 | da |
| Price Restrictions | 15 | -0.160 | -0.102 | -0.219 | 0 | 1 | -0.040 |  |
| Post-Termination Services | 182 | -0.158 | -0.147 | -0.170 | 4 | 4 | -0.049 | da |
| Covenant Not To Sue | 100 | -0.154 | -0.117 | -0.191 | 2 | 4 | -0.029 |  |
| Most Favored Nation | 28 | -0.153 | -0.148 | -0.157 | 1 | 0 | -0.033 |  |
| Revenue/Profit Sharing | 166 | -0.130 | -0.121 | -0.139 | 5 | 5 | -0.039 | da |
| Change Of Control | 121 | -0.100 | -0.101 | -0.098 | 2 | 2 | -0.024 |  |
| Volume Restriction | 82 | -0.089 | -0.075 | -0.103 | 2 | 2 | -0.018 |  |
| Liquidated Damages | 61 | -0.076 | -0.029 | -0.122 | 0 | 3 | -0.016 |  |
| Non-Compete | 119 | -0.071 | -0.058 | -0.085 | 1 | 1 | -0.020 |  |
| No-Solicit Of Customers | 34 | -0.054 | -0.038 | -0.071 | 0 | 0 | -0.006 |  |
| Competitive Restriction Exception | 76 | -0.040 | -0.026 | -0.053 | 0 | 0 | -0.012 |  |
| Insurance | 166 | -0.036 | +0.013 | -0.084 | 2 (3) | 2 (1) | -0.014 |  |
| Audit Rights | 214 | -0.026 | +0.006 | -0.058 | 0 | 2 | -0.003 |  |
| Expiration Date | 413 | -0.023 | -0.053 | +0.008 | 2 (1) | 2 (2) | -0.003 |  |
| Termination For Convenience | 183 | -0.020 | -0.018 | -0.022 | 2 | 2 (1) | -0.004 |  |
| Exclusivity | 180 | -0.008 | +0.006 | -0.022 | 0 | 0 | -0.004 |  |
| Non-Disparagement | 38 | +0.009 | +0.019 | -0.001 | 0 | 0 | +0.007 |  |
| Document Name | 510 | +0.027 | +0.023 | +0.030 | 3 | 3 | +0.001 | da |
| Unlimited/All-You-Can-Eat-License | 17 | +0.036 | +0.040 | +0.032 | 0 | 0 | +0.011 |  |
| Source Code Escrow | 13 | +0.037 | +0.026 | +0.048 | 0 | 1 | +0.023 |  |
| Joint Ip Ownership | 46 | +0.041 | +0.043 | +0.040 | 0 | 1 | +0.024 |  |
| Warranty Duration | 75 | +0.054 | +0.054 | +0.054 | 1 | 1 | +0.014 |  |
| Ip Ownership Assignment | 124 | +0.059 | +0.045 | +0.073 | 1 | 2 | +0.024 |  |
| Affiliate License-Licensor | 23 | +0.062 | +0.061 | +0.063 | 0 | 0 | -0.006 |  |
| Parties | 509 | +0.073 | +0.076 | +0.070 | 4 | 4 | +0.004 | da |
| Renewal Term | 176 | +0.084 | +0.105 | +0.063 | 2 | 2 | +0.012 |  |
| Affiliate License-Licensee | 59 | +0.096 | +0.082 | +0.110 | 0 | 1 | +0.017 |  |
| No-Solicit Of Employees | 59 | +0.103 | +0.117 | +0.089 | 3 | 2 (1) | +0.019 |  |
| Cap On Liability | 275 | +0.151 | +0.167 | +0.135 | 3 | 3 | +0.042 | da |
| Uncapped Liability | 111 | +0.152 | +0.165 | +0.139 | 3 | 2 | +0.040 |  |
| License Grant | 255 | +0.190 | +0.180 | +0.201 | 5 | 5 | +0.063 | da |
| Non-Transferable License | 138 | +0.205 | +0.190 | +0.219 | 4 | 4 | +0.067 | da |
| Anti-Assignment | 374 | +0.242 | +0.265 | +0.219 | 5 | 3 | +0.040 | da |
| Irrevocable Or Perpetual License | 70 | +0.246 | +0.246 | +0.246 | 4 | 4 | +0.095 | da |
| Third Party Beneficiary | 32 | +0.266 | +0.291 | +0.240 | 5 | 2 | +0.030 |  |
| Notice Period To Terminate Renewal | 111 | +0.273 | +0.288 | +0.257 | 4 | 3 | +0.037 | da |
| Agreement Date | 470 | +0.283 | +0.291 | +0.274 | 5 | 5 | +0.002 | da |
| Governing Law | 437 | +0.292 | +0.338 | +0.246 | 5 | 5 | +0.026 | da |
| Effective Date | 390 | +0.336 | +0.369 | +0.303 | 5 | 5 | +0.008 | da |

## Efekat splittera (bez reranka, RCTS i `struct_a` minus fiksni prozori)

Od 410 poređenja (kategorija × retriever × varijanta) za R_unique, značajan pad: 0, značajan rast: 66.
