Judge: openai/gpt-4o   selector: google/gemini-3.8-flash   accept: selector NED >= 0.8 and no Japanese seen

| method | n | NED ↑ (95% CI) | JPDet ↓ (95% CI) | note |
|---|---|---|---|---|
| calligrapher: seed 0 | 384 | 0.814 (0.788–0.838) | 0.049 (0.029–0.073) |  |
| calligrapher: auto-selected best of 2 | 384 | 0.847 (0.825–0.868) | 0.044 (0.023–0.065) |  |
| calligrapher: accepted only | 288 | 0.919 (0.903–0.934) | 0.000 (0.000–0.000) | yield 288/384 = 75% |
| plain | 384 | 0.822 (0.795–0.849) | 0.091 (0.062–0.122) |  |
| naive | 384 | 0.963 (0.950–0.974) | 0.359 (0.315–0.406) |  |
| original | 384 | 0.017 (0.010–0.025) | 0.768 (0.724–0.810) |  |
| Naive overlay (reported) | 92 | 0.892 | 0.511 | their set and judge |
| FLUX.1 Kontext (reported) | 92 | 0.539 | 0.277 | their set and judge |
| Qwen-Image-Edit (reported) | 92 | 0.567 | 0.455 | their set and judge |
| Gemini 3 Pro Image (reported) | 92 | 0.718 | 0.395 | their set and judge |
| OnomatoBridge (reported) | 92 | 0.783 | 0.225 | their set and judge |
