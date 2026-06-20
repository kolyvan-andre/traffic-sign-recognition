---
description: "Воркфлоу отладки проблем с обучением"
---

# /project:debug-training

Воркфлоу отладки проблем с обучением.

## Этапы

**Stage 1 — diagnostics** (глобальный агент)
Читает логи и JSON из `experiments/`, находит аномалии
(loss не падает, accuracy не растёт, NaN).

**Stage 2 — ml-trainer**
Реализует фикс.

**Stage 3 — colab-sync**
Выдаёт команду перезапуска с исправленными параметрами.
