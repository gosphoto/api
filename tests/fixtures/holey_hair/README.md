# holey_hair fixtures

Определение **дырявых волос** (риск, не диагноз «седина»): светлая низкоцветная
макушка по BiSeNet `CLASS_HAIR`, которую Gemini часто выгрызает в дыры на `#FFFFFF`.

| Split | Expect |
|-------|--------|
| `positive/` | `assess_holey_hair_risk(... )["risk"] is True` |
| `negative/` | `risk is False` (тёмная макушка) |
| `positive_edits/` | `edit_gemini` / `out` / `edit_replicate` для глаз |

Правило — в `MANIFEST.json` → `definition` и в `app/holey_hair.py`.
Корпус собран с прод-`pairs` (уникальные `in.jpg`).
