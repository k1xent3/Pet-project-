# Vision: куда развивать проект SteinerRL

## Контекст
- Сейчас есть минимальный прототип: загрузка маски из `payload.json`, сборка grid-графа, простая `SteinerEnv`, политика `GCNTerminalPolicy` и учебный скрипт с упрощённым REINFORCE/PPO. Метрики показывают плато — агент почти не учится.
- Конфигурация и данные смешаны: `config.yaml` указывает на `/content/...`, `load_mask` возвращает таблицу `coefs` вместо костов, forbidden-классы не учитываются. README повреждён кодировкой.

## Болевые точки
- **Классы/стоимости:** `load_mask` отдаёт `coefs_mask` (map из пикселей в id), а `env` и A* ожидают словарь стоимостей; forbidden из `classes.yaml` не используется. Результат — некорректные edge_cost и эвристики.
- **Трейнинг:** нет baseline/advantage, нет entropy bonus, шагов в эпизоде всего `len(terminals)+2` (агент не успевает завершить эпизод), нет маскирования уже подключённых терминалов.
- **Оценка/логирование:** только `metrics.json` с ретёрнами; нет сохранения путей/костов, нет валидации, нет сравнения с A* базлайном.
- **Данные/конфиг:** путь на GDrive, нет явного указания `classes.yaml`, нет кеша декодированной маски, кодировки в README/doc испорчены.
- **Тесты/надёжность:** минимум покрытий, нет проверок на недостижимые терминалы, нет smoke-тестов для train/eval.

## Ближайшие шаги (1–2 дня)
1) **Развести данные:** в `config.yaml` добавить `classes_path` и использовать `data/classes.yaml` как источник стоимостей/forbidden; `coefs` из payload трактовать как mapping пиксель→class_id. Записать декодированную маску в `data/decoded_mask.npy` для повторного использования.
2) **Починить env/граф:** в `mask_to_graph` и A* использовать `cost` и `forbidden`; при построении стейта отмечать walkable клетки и валидировать root/terminals. Добавить выброс, если goal не walkable.
3) **Улучшить петлю обучения:** увеличить `max_steps` (например, `3 * len(terminals)`), штраф за повторное действие заменить на masking (действия по уже подключённым терминалам не допускаются), сохранять итоговый путь/стоимость в `metrics.json`.
4) **Логи и валидация:** после каждой N эпизодов гонять `eval.py` на фиксированных seed/эпизодах и логировать средний cost/длину пути; складывать в `runs/*/eval.json`. Добавить простой tqdm и печать последних reward/cost.
5) **Документация:** исправить кодировку README и выписать валидные команды запуска (без /content), короткое HowTo по данным.

## Среднесрочно (1–2 недели)
1) **Нормальный PPO:** actor-critic с value head, GAE/advantages, entropy bonus, clip, grad clipping, mini-bатчи и буфер траекторий. В логах — policy loss/value loss/entropy/kl.
2) **Модель:** расширить GCN (больше слоёв/hidden_dim, dropout, LayerNorm), включить связи между терминалами или attention для агрегирования. Добавить фичи: forbidden mask, расстояния до root/терминалов, степень узла.
3) **Эксперименты:** конфиги для сетки гиперпараметров (lr, entropy, gamma, hidden_dim, steps_per_update), скрипт повторяемых запусков с разными seed и агрегацией результатов.
4) **Качество данных:** добавить генерацию синтетических карт (разные размеров/плотности препятствий) и раздельные train/val сплиты; опционально аугментации (кропы/флипы).
5) **Тесты:** smoke для train/eval (1 эпизод), тест корректности A* и mask_to_graph (forbidden, 4/8 connectivity), unit на cropping координат.

## Долгосрочно (3–4 недели)
- **Сильнее модель:** GAT/GCN c edge weights, policy с action masking и pointer-network стилем выбора терминала, критик по глобальному состоянию графа.
- **Reward shaping:** учитывать длину/стоимость пути, бонус за подключение терминалов, штраф за попытки в недостижимые цели.
- **Отладка и визуализация:** сохранить построенные Steiner-пути как картинки/GeoJSON, добавлять heatmap выбранных действий.
- **Инфраструктура:** интеграция с WandB/MLflow, Docker/venv setup, makefile для train/eval/test, CI на линтеры и тесты.
- **Риск-менеджмент:** graceful handling недостижимых терминалов, таймауты поиска, явные ошибки при пустых валидных стартовых узлах.

## Критерий готовности к «нормальному» обучению
- Данные читаются из локальных путей, классы/forbidden применяются к графу.
- Env завершается, когда все терминалы подключены или цель недостижима; train/eval логируют cost/paths.
- PPO с value head/GAE и маскированием действий даёт убывающий cost на вал-сплите в нескольких разных seed.

## Planned changes (focused scope)
- **Graph observation uses real grid adjacency:** replace star-only `edge_index` in `SteinerEnv.graph_obs()` with 4/8-neighbor edges derived from the mask so the GCN sees actual connectivity and obstacles.
- **Simplify action space:** policy selects only the next terminal; the start node is chosen deterministically as the cheapest A* path from any connected node in the current tree.
- **Training/Eval alignment:** update train/eval to use the simplified action and the same graph construction; ensure eval includes greedy A* baseline and reports `mean_cost_model <= mean_cost_baseline` with 100% completion.
- **Success criteria:** accept the model for deployment only if it is not worse than greedy A* on mean cost and always connects all terminals.
