# Семантичний пошук за науковими статтями arXiv

## Мета роботи

Метою роботи було побудувати пошуковий прототип для наукових статей arXiv, у якому документи знаходяться не лише за буквальним збігом слів, а й за змістом запиту. Для цього було підготовлено підмножину датасету, сформовано векторні представлення текстів за допомогою SPECTER2, завантажено їх у Pinecone та реалізовано семантичний пошук із фільтрами. Окремо порівнюються дві стратегії розбиття довгих анотацій на чанки. Додатково реалізовано гібридний пошук BM25 і векторного пошуку з об'єднанням результатів через Reciprocal Rank Fusion (RRF).

У роботі використано такі основні компоненти:

- **Дані:** arXiv Dataset із Kaggle, поля `id`, `title`, `abstract`, `authors`, `versions`, `categories`.
- **Модель:** `allenai/specter2_base` із proximity adapter для документів та adhoc-query adapter для коротких запитів.
- **Векторна база:** Pinecone Serverless.
- **Локальна обробка:** Python, pandas, NumPy, PyTorch та бібліотеки Hugging Face.
- **Повнотекстовий пошук:** BM25 із бібліотеки `rank-bm25`.

## Структура проєкту

```text
.
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
├── results/                           # фактичні підсумки запусків 01–06
├── arxiv-metadata-oai-snapshot.json   # вихідний датасет, локальний файл
├── data/
│   └── arxiv_subset.parquet           # створюється скриптом 01
├── embeddings/
│   └── embeddings.npy                 # створюється скриптом 02
└── scripts/
    ├── common.py                      # спільні функції SPECTER2 і Pinecone
    ├── 01_prepare_data.py
    ├── 02_embed.py
    ├── 03_load_to_pinecone.py
    ├── 04_search.py
    ├── 05_chunking.py
    └── 06_hybrid_search.py            # додатковий крок
```

Файли `.env`, `arxiv-metadata-oai-snapshot.json`, `data/` та `embeddings/` не додаються до Git. Налаштування середовища й порядок запуску описані нижче.

## Відтворення роботи

Для запуску потрібен Python 3.11 або 3.12, встановлені залежності з `requirements.txt`, вихідний Kaggle JSONL-файл і API-ключ Pinecone. Після створення та активації віртуального середовища залежності встановлюються командою:

```bash
pip install -r requirements.txt
```

Доступ до датасету налаштовується через Kaggle API. Після конфігурації Kaggle CLI завантажте вихідний файл у корінь проєкту:

```bash
kaggle datasets download -d Cornell-University/arxiv --unzip
```

У результаті поруч із README має бути `arxiv-metadata-oai-snapshot.json`. У корені проєкту також потрібно створити `.env` на основі `.env.example` та додати власний `PINECONE_API_KEY`. Для serverless регіону можна задати `PINECONE_CLOUD` і `PINECONE_REGION`; за замовчуванням код використовує `aws` та `us-east-1`. Облікові дані Kaggle та Pinecone не додаються до репозиторію.

Скрипти виконуються послідовно з кореневої директорії проєкту:

```bash
python scripts/01_prepare_data.py
python scripts/02_embed.py
python scripts/03_load_to_pinecone.py
python scripts/04_search.py
python scripts/05_chunking.py
```

`06_hybrid_search.py` є додатковим кроком і запускається після успішного виконання попередніх скриптів:

```bash
python scripts/06_hybrid_search.py
```

### Призначення скриптів

| Скрипт | Призначення | Основний результат |
|---|---|---|
| `01_prepare_data.py` | Переглядає JSONL і формує відтворювану вибірку по 2 000 статей із п’яти категорій за 2017+ роки методом reservoir sampling. | `data/arxiv_subset.parquet` (10 000 статей) |
| `02_embed.py` | Формує рядок `title + " [SEP] " + abstract`, отримує та нормалізує ембеддинги SPECTER2. | `embeddings/embeddings.npy`, вектори розмірності 768 |
| `03_load_to_pinecone.py` | Створює індекс `arxiv-papers` за потреби та завантажує вектори з метаданими батчами. | Pinecone index `arxiv-papers` |
| `04_search.py` | Виконує семантичний пошук, пошук із метаданими-фільтрами та локальне порівняння cosine, dot product і L2. | Три пошукові сценарії та три локальні top-5 |
| `05_chunking.py` | Вибирає 30 найдовших анотацій, створює fixed-size і sentence-aware чанки та індексує їх окремо. | `arxiv-chunks-fixed` і `arxiv-chunks-semantic` |
| `06_hybrid_search.py` | Порівнює BM25 і векторний пошук та об'єднує їх ранжування за RRF. | BM25, vector і hybrid top-5 для трьох запитів |

## Частина 1. Підготовка даних і вибір інструментів

### 1.1. Підготовка датасету

Для роботи використано Kaggle arXiv Dataset. Замість послідовного відбору перших 10 000 записів сформовано відтворювану вибірку з п'яти напрямів, які безпосередньо пов'язані з машинним навчанням, обробкою природної мови та комп'ютерним зором. У вибірку потрапляли записи з роком публікації не раніше 2017 року та однією з основних категорій `cs.AI`, `cs.CL`, `cs.CV`, `cs.LG` або `stat.ML`.

Основною вважається перша категорія у полі `categories` arXiv. Щоб не завантажувати весь JSONL у пам'ять, для кожної категорії використано reservoir sampling. Вибірка формується незалежно в межах кожної категорії: по 2 000 записів, `RANDOM_SEED = 42`. Після відбору записи сортуються за роком, категорією та arXiv ID. Рік визначається за датою створення першої версії `versions[0].created`; якщо це поле відсутнє або не розбирається, використовується `update_date`.

Під час запуску було переглянуто 3 294 281 коректний JSONL-запис; некоректних JSON-рядків не виявлено. Кількість доступних записів, що відповідали часовому та категорійному фільтрам, була достатньою для виконання всіх п'яти квот.

**Кількість відповідних статей у вихідному файлі**

| Основна категорія | Доступно записів | Відібрано |
|---|---:|---:|
| `cs.AI` | 47 326 | 2 000 |
| `cs.CL` | 89 816 | 2 000 |
| `cs.CV` | 163 582 | 2 000 |
| `cs.LG` | 149 284 | 2 000 |
| `stat.ML` | 18 802 | 2 000 |
| **Разом** | **468 810** | **10 000** |

**Підсумковий розподіл вибірки за категоріями**

| Категорія | Кількість |
|---|---:|
| `cs.AI` | 2 000 |
| `cs.CL` | 2 000 |
| `cs.CV` | 2 000 |
| `cs.LG` | 2 000 |
| `stat.ML` | 2 000 |

**Розподіл за роками**

| Рік | Статей | Рік | Статей |
|---:|---:|---:|---:|
| 2017 | 378 | 2022 | 736 |
| 2018 | 463 | 2023 | 1 047 |
| 2019 | 525 | 2024 | 1 321 |
| 2020 | 682 | 2025 | 1 670 |
| 2021 | 749 | 2026 | 2 429 |

Отже, вибірка охоплює 2017–2026 роки та має однакову кількість статей у кожній із п'яти категорій. Розподіл за роками не є рівномірним: він відображає фактичну кількість доступних робіт у відповідних часових межах і результат випадкового відбору з фіксованим seed.

**Приклад запису з підготовленого Parquet**

```python
{
    'id': '1701.04663',
    'title': 'Intrinsically Motivated Acquisition of Modular Slow Features for Humanoids in Continuous and Non-Stationary Environments',
    'authors': 'Kompella Varun Raj, Wiskott Laurenz',
    'year': 2017,
    'category': 'cs.AI'
}
```

Повна анотація зберігається у Parquet. Підсумковий файл: `data/arxiv_subset.parquet` (10 000 записів, поля `id`, `title`, `abstract`, `authors`, `year`, `category`).

### 1.2. Вибір інструментів

#### Pinecone, Qdrant і Chroma

**Pinecone** було обрано як керовану векторну базу даних. У цьому сценарії не потрібно самостійно підтримувати сервер, налаштовувати реплікацію, оновлення чи масштабування індексу: ці завдання бере на себе сервіс. Це спрощує навчальний експеримент і дозволяє зосередитися на ембеддингах та пошуку. Недоліками є залежність від зовнішнього сервісу, обмеження конкретного тарифу та необхідність передавати вектори й метадані провайдеру. Безкоштовний Starter підходить для невеликої навчальної колекції, але має ліміти на сховище, читання, записи й трафік.

**Qdrant** має open-source реалізацію під ліцензією Apache 2.0. Його можна запускати локально в контейнері, на власному сервері або в Kubernetes; також доступний керований Qdrant Cloud. Self-hosted варіант дає контроль над розміщенням даних, мережевим доступом і конфігурацією, але відповідальність за ресурси, моніторинг, резервне копіювання та оновлення залишається на команді. Qdrant варто обирати, коли потрібен контроль над інфраструктурою або приватне розгортання, а managed cloud — коли потрібне кероване середовище.

**Chroma** також має open-source ядро під Apache 2.0. Для прототипів зручний локальний режим із persistent storage; окремо можна запустити сервер, до якого підключатимуться клієнти. Такий варіант простий для експериментів і невеликих застосунків. Проте перед використанням у production потрібно окремо перевірити продуктивність на власному навантаженні, спосіб розгортання та операційні вимоги. На дату підготовки роботи Chroma повідомила про згортання саме Chroma Cloud: запис у hosted-сервісі було вимкнено 7 грудня 2026 року, а читання має бути вимкнене 22 грудня 2026 року. Це не означає припинення open-source ChromaDB.

За продуктивністю некоректно оголошувати одну з цих баз безумовним переможцем. Результат залежить від кількості векторів, їхньої розмірності, типу індексу, фільтрів, розміру payload, апаратних ресурсів і паралельності запитів. Для практичного вибору я б порівнював recall@k і latency на одному наборі даних та однакових запитах. Для цієї роботи Pinecone є зручним керованим варіантом; Qdrant я розглядав би для self-hosted або контрольованої інфраструктури; Chroma — для локального прототипування.

#### Чому SPECTER2

Модель `allenai/specter2_base` обрано тому, що вона орієнтована на представлення наукових документів. Згідно з карткою моделі, SPECTER2 навчалася на понад 6 мільйонах triplets наукових цитувань, а task-specific adapters додатково навчалися для форматів **Classification, Regression, Proximity (Retrieval) та Adhoc Search**. Це відповідає предметній області датасету краще, ніж універсальна модель `sentence-transformers/all-MiniLM-L6-v2`, яка призначена для загальних sentence/paragraph embeddings, пошуку семантично подібних текстів і кластеризації.

У реалізації використовується не лише базова модель. Для індексації статей активується adapter `allenai/specter2` (proximity/retrieval), а для коротких природномовних запитів — `allenai/specter2_adhoc_query`. Вектори формуються за першим токеном `[CLS]` (`last_hidden_state[:, 0, :]`), після чого нормалізуються. Це відповідає прикладу інференсу в картці моделі та репозиторії AllenAI.

#### Вибір метрики схожості

Картка `allenai/specter2_base` описує рекомендований спосіб отримання вектора та task-specific adapters, але не встановлює обов'язкову метрику між cosine, dot product і L2. У проєкті використано `dotproduct` як узгоджене рішення для нормалізованих векторів. Оскільки довжина кожного вектора дорівнює одиниці, скалярний добуток еквівалентний cosine similarity. Важливо, щоб однакова нормалізація застосовувалася і до ембеддингів документів, і до запиту.

### 1.3. Отримання ембеддингів

Для кожної статті текст для кодування формується у форматі:

```text
title + " [SEP] " + abstract
```

Кодування виконується батчами по 32 записи. Токенізатор обрізає надто довгі послідовності до 512 токенів. Отримані CLS-вектори мають 768 вимірів і L2-нормалізуються. Нормалізація дає змогу порівнювати документи за dot product без впливу різної довжини їхніх векторів.

**Результат генерації ембеддингів**

```text
Оброблено текстів: 10,000
Розмірність ембеддингів: 768
Норма першого ембеддингу: 1.000000
Збережено ембеддинги: embeddings/embeddings.npy
```

Для одиничних векторів `a` і `b` косинусна схожість дорівнює:

\[
\operatorname{cos}(a,b)=\frac{a\cdot b}{\|a\|\,\|b\|}.
\]

Після L2-нормалізації \(\|a\|=\|b\|=1\), тому:

\[
\operatorname{cos}(a,b)=a\cdot b.
\]

Отже, cosine similarity і dot product дають однакові значення та однакове ранжування для нормалізованих векторів.

## Частина 2. Завантаження даних і метадані

Для зберігання векторів створюється Pinecone index `arxiv-papers` із розмірністю 768 та метрикою `dotproduct`. Записи завантажуються батчами по 200 векторів. Ідентифікатор запису формується як `paper_<номер рядка>`; індекс рядка відповідає позиції документа у Parquet після скидання індексу DataFrame.

До metadata додаються `arxiv_id`, `title`, `abstract`, `authors`, `year` і `category`. У Pinecone передається скорочена анотація до 500 символів та рядок авторів до 200 символів. Повна анотація залишається у Parquet, щоб її можна було відновити за `arxiv_id` після пошуку. Такий підхід зменшує обсяг metadata і не вимагає зберігати весь текст у векторному індексі.

**Результат завантаження**

```text
Усього векторів в індексі 'arxiv-papers': 10,000
ID відповідають рядкам DataFrame: paper_0, paper_1, ...
```

## Частина 3. Пошукові запити та порівняння метрик

### Семантичний пошук

Для базової перевірки використовується запит:

```text
teaching machines to recognize objects in pictures
```

Скрипт повертає п'ять найближчих статей, назву, arXiv ID, категорію, рік, score та фрагмент анотації. У новій вибірці першим результатом стала стаття *Visual Physics: Discovering Physical Laws from Videos* (cs.CV, 2019, score 0.7804). Вона пов'язана з візуальним сприйняттям і навчанням на відео, але не описує безпосередньо класифікацію зображень. Тому це часткове, а не повне тематичне співпадіння.

**Top-5 семантичного пошуку**

| № | Стаття | Категорія, рік | arXiv ID | Score |
|---:|---|---|---|---:|
| 1 | Visual Physics: Discovering Physical Laws from Videos | cs.CV, 2019 | `1911.11893` | 0.7804 |
| 2 | Learning First-Order Symbolic Planning Representations That Are Grounded | cs.AI, 2022 | `2204.11902` | 0.7747 |
| 3 | AiBAT: Artificial Intelligence/Instructions for Build, Assembly, and Test | cs.AI, 2024 | `2410.02955` | 0.7707 |
| 4 | Learning to Complement Humans | cs.AI, 2020 | `2005.00582` | 0.7685 |
| 5 | Towards Modular Algorithm Induction | cs.LG, 2020 | `2003.04227` | 0.7680 |

### Пошук із фільтрами

Перевіряються два сценарії:

1. Запит `reinforcement learning` із фільтрами `category = cs.LG` та `year >= 2022` (поріг, отриманий у запуску 2026 року).
2. Запит `deep learning methods` із фільтром `year < 2022`, без обмеження категорії.

Перший сценарій повернув п'ять робіт із категорії `cs.LG`, присвячених reinforcement learning. Другий повернув публікації 2017–2020 років про deep learning, оптимізацію та узагальнювальну здатність нейронних мереж.

**Фільтр A — `reinforcement learning`, `category=cs.LG`, `year >= 2022`**

| № | Стаття | Рік | arXiv ID | Score |
|---:|---|---:|---|---:|
| 1 | The Three Regimes of Offline-to-Online Reinforcement Learning | 2025 | `2510.01460` | 0.8479 |
| 2 | A Survey of In-Context Reinforcement Learning | 2025 | `2502.07978` | 0.8435 |
| 3 | Transformers in Reinforcement Learning: A Survey | 2023 | `2307.05979` | 0.8395 |
| 4 | The RL Perceptron: Generalisation Dynamics of Policy Learning in High Dimensions | 2023 | `2306.10404` | 0.8391 |
| 5 | EvoRubrics: Dynamic Rubrics as Rewards via Adversarial Co-Evolution for LLM Reinforcement Learning | 2026 | `2606.23038` | 0.8371 |

**Фільтр B — `deep learning methods`, `year < 2022`**

| № | Стаття | Категорія, рік | arXiv ID | Score |
|---:|---|---|---|---:|
| 1 | A Selective Overview of Deep Learning | stat.ML, 2019 | `1904.05526` | 0.8234 |
| 2 | Optimization Methods for Supervised Machine Learning: From Linear Models to Deep Learning | stat.ML, 2017 | `1706.10207` | 0.8076 |
| 3 | Fantastic Generalization Measures and Where to Find Them | cs.LG, 2019 | `1912.02178` | 0.8054 |
| 4 | Fine-Grained Stochastic Architecture Search | cs.LG, 2020 | `2006.09581` | 0.8002 |
| 5 | TreeGrad: Transferring Tree Ensembles to Neural Networks | stat.ML, 2019 | `1904.11132` | 0.7987 |

### Порівняння cosine, dot product і L2

Для локального порівняння використовується той самий query embedding та матриця ембеддингів у `embeddings.npy`. Cosine similarity і dot product сортуються за спаданням score, а L2 distance — за зростанням відстані.

**Локальні результати top-5**

| № | Стаття | Cosine | Dot product | L2 distance |
|---:|---|---:|---:|---:|
| 1 | Visual Physics: Discovering Physical Laws from Videos | 0.780347 | 0.780347 | 0.662801 |
| 2 | Learning First-Order Symbolic Planning Representations That Are Grounded | 0.774746 | 0.774746 | 0.671199 |
| 3 | AiBAT: Artificial Intelligence/Instructions for Build, Assembly, and Test | 0.770810 | 0.770810 | 0.677038 |
| 4 | Learning to Complement Humans | 0.768495 | 0.768495 | 0.680449 |
| 5 | Towards Modular Algorithm Induction | 0.768007 | 0.768007 | 0.681166 |

Для всіх трьох метрик порядок документів збігся. Значення cosine і dot product також однакові з точністю до виведеної числової точності. L2 має іншу шкалу, але мінімальна відстань відповідає максимальній косинусній схожості для нормалізованих векторів.

Оскільки embeddings мають одиничну L2-норму, top-5 для цих трьох метрик очікувано збігається. Якби вектори не були нормалізовані, dot product і L2 могли б враховувати ще й довжину вектора та давати інше ранжування.

## Частина 4. Chunking

Для експерименту вибрано 30 статей із найдовшими анотаціями у новій підмножині даних. Той самий набір статей оброблено двома способами:

- **Fixed-size:** чанк до 120 слів, overlap 20 слів.
- **Semantic (sentence-aware):** речення додаються до чанка, доки загальна кількість слів не перевищить 120; між сусідніми чанками повторюється одне попереднє речення. Надто довге окреме речення за потреби розбивається fixed-size способом.

Для кожної стратегії створено `title + " [SEP] " + chunk_text`, після чого отримано нормалізовані SPECTER2 embeddings. Вектори завантажено до окремих індексів `arxiv-chunks-fixed` і `arxiv-chunks-semantic`.

**Кількість створених чанків та векторів**

| Показник | Fixed-size | Semantic |
|---|---:|---:|
| Вибрано статей | 30 | 30 |
| Створено чанків | 91 | 119 |
| Векторів у Pinecone після очищення індексів | 91 | 119 |

Semantic chunking створив на 28 чанків більше (приблизно на 30,8%).

### Запит 1 — `transformer architectures for language understanding`

| Стратегія | № | Стаття | Chunk | Score |
|---|---:|---|---:|---:|
| Fixed-size | 1 | Language Models Can Manufacture and Scale Looped Transformers via Weight Rewriting | 1 | 0.8068 |
| Fixed-size | 2 | Language Models Can Manufacture and Scale Looped Transformers via Weight Rewriting | 0 | 0.8047 |
| Fixed-size | 3 | Language Models Can Manufacture and Scale Looped Transformers via Weight Rewriting | 2 | 0.7928 |
| Fixed-size | 4 | Total Cost of Agency: Exact Attribution of Memory Injection Cost in Multi-Agent LLM Workflows | 0 | 0.7544 |
| Fixed-size | 5 | Zero-shot evaluation of open vision-language models as System 1 decision models on radiology tasks | 2 | 0.7536 |
| Semantic | 1 | Language Models Can Manufacture and Scale Looped Transformers via Weight Rewriting | 3 | 0.8118 |
| Semantic | 2 | Language Models Can Manufacture and Scale Looped Transformers via Weight Rewriting | 0 | 0.8079 |
| Semantic | 3 | Language Models Can Manufacture and Scale Looped Transformers via Weight Rewriting | 1 | 0.8056 |
| Semantic | 4 | Language Models Can Manufacture and Scale Looped Transformers via Weight Rewriting | 2 | 0.8022 |
| Semantic | 5 | Zero-shot evaluation of open vision-language models as System 1 decision models on radiology tasks | 3 | 0.7555 |

### Запит 2 — `methods for learning from limited labeled data`

| Стратегія | № | Стаття | Chunk | Score |
|---|---:|---|---:|---:|
| Fixed-size | 1 | Weak to Strong Learning from Aggregate Labels | 2 | 0.7594 |
| Fixed-size | 2 | Weak to Strong Learning from Aggregate Labels | 0 | 0.7495 |
| Fixed-size | 3 | Weak to Strong Learning from Aggregate Labels | 1 | 0.7458 |
| Fixed-size | 4 | Machine Learning Beyond Statistical Consistency for Hybrid AI | 1 | 0.7420 |
| Fixed-size | 5 | Beyond Unconstrained Features: Neural Collapse for Shallow Neural Networks with General Data | 1 | 0.7364 |
| Semantic | 1 | Weak to Strong Learning from Aggregate Labels | 3 | 0.7569 |
| Semantic | 2 | Weak to Strong Learning from Aggregate Labels | 2 | 0.7532 |
| Semantic | 3 | Weak to Strong Learning from Aggregate Labels | 1 | 0.7504 |
| Semantic | 4 | Weak to Strong Learning from Aggregate Labels | 0 | 0.7493 |
| Semantic | 5 | Beyond Unconstrained Features: Neural Collapse for Shallow Neural Networks with General Data | 2 | 0.7413 |

### Запит 3 — `neural networks for image classification`

| Стратегія | № | Стаття | Chunk | Score |
|---|---:|---|---:|---:|
| Fixed-size | 1 | Active learning with MaskAL reduces annotation effort for training Mask R-CNN | 0 | 0.7873 |
| Fixed-size | 2 | Active learning with MaskAL reduces annotation effort for training Mask R-CNN | 2 | 0.7848 |
| Fixed-size | 3 | Active learning with MaskAL reduces annotation effort for training Mask R-CNN | 1 | 0.7789 |
| Fixed-size | 4 | Training Multi-Layer Over-Parametrized Neural Network in Subquadratic Time | 1 | 0.7677 |
| Fixed-size | 5 | Discrete Function Bases and Convolutional Neural Networks | 0 | 0.7671 |
| Semantic | 1 | Active learning with MaskAL reduces annotation effort for training Mask R-CNN | 0 | 0.7975 |
| Semantic | 2 | Active learning with MaskAL reduces annotation effort for training Mask R-CNN | 2 | 0.7849 |
| Semantic | 3 | Active learning with MaskAL reduces annotation effort for training Mask R-CNN | 1 | 0.7761 |
| Semantic | 4 | Discrete Function Bases and Convolutional Neural Networks | 0 | 0.7692 |
| Semantic | 5 | Beyond Unconstrained Features: Neural Collapse for Shallow Neural Networks with General Data | 2 | 0.7688 |

За трьома запитами обидві стратегії переважно знаходять однакові релевантні статті, але можуть вибирати різні фрагменти та змінювати порядок. У першому та третьому запитах найвищий score отримано Semantic-стратегією; у другому — Fixed-size. Кілька позицій top-5 при цьому займають різні чанки однієї й тієї самої статті. Це означає, що поточний пошук ранжує фрагменти, а не унікальні публікації.

Overlap допомагає не втрачати контекст на межі чанків, але збільшує кількість векторів і може створювати дублікати в top-k. Для користувацької системи наступним покращенням було б групування результатів за `arxiv_id` або обмеження кількості фрагментів від однієї статті. За цим невеликим експериментом не можна зробити висновок, що Semantic chunking універсально кращий: для повноцінної оцінки потрібні більше запитів та розмічені релевантні документи.

## Частина 5. Гібридний пошук BM25 + vector + RRF (додаткова)

Цю частину реалізовано як додаткову. Локальний BM25-індекс будується за об'єднаними заголовками й анотаціями всіх 10 000 статей. Для векторної частини використовується Pinecone index `arxiv-papers` і query adapter SPECTER2. Кожен метод повертає до десяти кандидатів, після чого їхні ранжовані списки об'єднуються через Reciprocal Rank Fusion. У коді використано `k = 60`, у звіті наведено top-5.

Формула RRF:

\[
\operatorname{RRF}(d)=\sum_{r\in R(d)}\frac{1}{k+r},
\]

де `r` — позиція документа в одному з ранжованих списків, а сума враховує списки, у яких документ присутній. Метод використовує ранги, а не намагається безпосередньо порівнювати BM25 score з vector similarity.

Для перевірки використано запити `BERT fine-tuning`, `Yann LeCun convolutional networks` та `making computers understand human emotions from text`.

### Запит 1 — `BERT fine-tuning`

**BM25 top-5**

| № | Стаття | Score |
|---:|---|---:|
| 1 | Optimizing small BERTs trained for German NER | 12.052422 |
| 2 | End-to-End Open-Domain Question Answering with BERTserini | 11.885066 |
| 3 | How Good Are LLMs at Out-of-Distribution Detection? | 10.968549 |
| 4 | Backdoor Pre-trained Models Can Transfer to All | 10.936725 |
| 5 | Fine-Grained Japanese Clinical Named Entity Recognition: A Controlled Comparison of BERT and Open-Weight Large Language Models | 10.602710 |

**Pinecone vector top-5**

| № | Стаття | Score |
|---:|---|---:|
| 1 | The Three Regimes of Offline-to-Online Reinforcement Learning | 0.812933 |
| 2 | Game Solving with Online Fine-Tuning | 0.806006 |
| 3 | HALO: Hindsight-Augmented Learning for Online Auto-Bidding | 0.797520 |
| 4 | Contextual Bandits with Continuous Actions: Smoothing, Zooming, and Adapting | 0.797234 |
| 5 | Bernoulli-LoRA: A Theoretical Framework for Randomized Low-Rank Adaptation | 0.797127 |

**Hybrid RRF top-5 (`k=60`)**

| № | Стаття | RRF |
|---:|---|---:|
| 1 | Optimizing small BERTs trained for German NER | 0.016393 |
| 2 | The Three Regimes of Offline-to-Online Reinforcement Learning | 0.016393 |
| 3 | Game Solving with Online Fine-Tuning | 0.016129 |
| 4 | End-to-End Open-Domain Question Answering with BERTserini | 0.016129 |
| 5 | How Good Are LLMs at Out-of-Distribution Detection? | 0.015873 |

### Запит 2 — `Yann LeCun convolutional networks`

**BM25 top-5**

| № | Стаття | Score |
|---:|---|---:|
| 1 | Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning | 9.767117 |
| 2 | On the rate of convergence of image classifiers based on convolutional neural networks | 9.749557 |
| 3 | Generalization Bounds for Convolutional Neural Networks | 9.723498 |
| 4 | Indirect Adversarial Attacks via Poisoning Neighbors for Graph Convolutional Networks | 9.684003 |
| 5 | Generalizing Convolutional Neural Networks for Equivariance to Lie Groups on Arbitrary Continuous Data | 9.391239 |

**Pinecone vector top-5**

| № | Стаття | Score |
|---:|---|---:|
| 1 | PEIRA: Learning Predictive Encoders through Inter-View Regressor Alignment | 0.741154 |
| 2 | A Selective Overview of Deep Learning | 0.738751 |
| 3 | Neural Logic Machines | 0.735012 |
| 4 | Deep Convolutional Networks as shallow Gaussian Processes | 0.734939 |
| 5 | Constructing Deep Neural Networks by Bayesian Network Structure Learning | 0.734691 |

**Hybrid RRF top-5 (`k=60`)**

| № | Стаття | RRF |
|---:|---|---:|
| 1 | Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning | 0.016393 |
| 2 | PEIRA: Learning Predictive Encoders through Inter-View Regressor Alignment | 0.016393 |
| 3 | A Selective Overview of Deep Learning | 0.016129 |
| 4 | On the rate of convergence of image classifiers based on convolutional neural networks | 0.016129 |
| 5 | Generalization Bounds for Convolutional Neural Networks | 0.015873 |

### Запит 3 — `making computers understand human emotions from text`

**BM25 top-5**

| № | Стаття | Score |
|---:|---|---:|
| 1 | Quantification of emotions in decision making | 15.966183 |
| 2 | A Sentiment-and-Semantics-Based Approach for Emotion Detection in Textual Conversations | 15.052410 |
| 3 | Generative Emotion Cause Explanation in Multimodal Conversations | 14.443389 |
| 4 | Real-time Facial Expression Recognition "In The Wild" by Disentangling 3D Expression from Identity | 14.228581 |
| 5 | Multimodal Machine Translation with Embedding Prediction | 13.692979 |

**Pinecone vector top-5**

| № | Стаття | Score |
|---:|---|---:|
| 1 | Large Language Models on Fine-grained Emotion Detection Dataset with Data Augmentation and Transfer Learning | 0.801855 |
| 2 | A Sentiment-and-Semantics-Based Approach for Emotion Detection in Textual Conversations | 0.798578 |
| 3 | Transformer based ensemble for emotion detection | 0.788753 |
| 4 | Adapting a Language Model for Controlled Affective Text Generation | 0.786505 |
| 5 | EMOTHAW: A novel database for emotional state recognition from handwriting | 0.783273 |

**Hybrid RRF top-5 (`k=60`)**

| № | Стаття | RRF |
|---:|---|---:|
| 1 | A Sentiment-and-Semantics-Based Approach for Emotion Detection in Textual Conversations | 0.032258 |
| 2 | Quantification of emotions in decision making | 0.016393 |
| 3 | Large Language Models on Fine-grained Emotion Detection Dataset with Data Augmentation and Transfer Learning | 0.016393 |
| 4 | Transformer based ensemble for emotion detection | 0.015873 |
| 5 | Generative Emotion Cause Explanation in Multimodal Conversations | 0.015873 |

У третьому запиті стаття *A Sentiment-and-Semantics-Based Approach for Emotion Detection in Textual Conversations* посіла друге місце і в BM25, і у vector search. RRF підняв її на перше місце у hybrid-видачі (0.032258), оскільки документ отримав внесок від обох списків. Це наочний приклад переваги об'єднання ранжувань.

Водночас гібридний метод не гарантує, що кожен результат буде релевантним. Для `BERT fine-tuning` BM25 повернув дві роботи з BERT у перших позиціях, тоді як vector top-5 переважно містив роботи про reinforcement learning та online fine-tuning. Для запиту про Yann LeCun BM25 краще відобразив тему convolutional networks, а vector видача була ширшою за змістом. Отже, внесок методів залежить від формулювання запиту: BM25 корисний для точних назв і термінів, векторний пошук — для семантичних зв'язків, а RRF поєднує їхні ранги.

RRF score не є ймовірністю релевантності. Він показує суму внесків позицій документа у вихідних ранжованих списках. Тому ці значення варто використовувати для порівняння документів усередині конкретної RRF-видачі, а не трактувати як відсоток точності.

## Частина 6. Аналіз і висновки

### 6.1. Семантичний пошук і пошук за ключовими словами

Результати показали, що BM25 і векторний пошук мають різні сильні сторони. BM25 краще підходить для конкретних термінів, назв моделей та абревіатур. Наприклад, для запиту `BERT fine-tuning` у перших двох позиціях BM25 з'явилися *Optimizing small BERTs trained for German NER* та *End-to-End Open-Domain Question Answering with BERTserini*. Векторний top-5 для цього самого запиту був менш точним: серед перших результатів були роботи про offline-to-online reinforcement learning, online fine-tuning та contextual bandits.

Для запиту `Yann LeCun convolutional networks` BM25 повернув декілька робіт, безпосередньо пов'язаних із convolutional neural networks. Векторний пошук знайшов ширші за тематикою матеріали про predictive encoders, deep learning та neural networks. Це показує, що семантична близькість не завжди зберігає конкретний аспект запиту — у цьому випадку ім'я дослідника.

Найкраще взаємне доповнення видно на запиті `making computers understand human emotions from text`. BM25 повернув *A Sentiment-and-Semantics-Based Approach for Emotion Detection in Textual Conversations* на другому місці, і vector search також поставив цю статтю на друге місце. Після RRF вона стала першою у hybrid-видачі з score 0.032258. Це підтверджує користь об'єднання ранжувань, коли документ має високі позиції в обох методах.

Отже, BM25 доцільний для пошуку за точними термінами, а embeddings — для природномовних перефразувань і тематичної близькості. Hybrid RRF може поєднати обидва сигнали, але не виправляє автоматично нерелевантні результати, якщо обидва вихідні списки слабкі.

### 6.2. Вплив розміру чанка

На 30 найдовших анотаціях Fixed-size створив 91 чанк, а Semantic — 119. Sentence-aware розбиття сформувало на 28 фрагментів більше, тобто приблизно на 30,8%. Для двох із трьох запитів Semantic отримав вищий score першого результату: 0.8118 проти 0.8068 для Transformer і 0.7975 проти 0.7873 для image classification. Для запиту про обмежену кількість розмічених даних трохи вищий score був у Fixed-size: 0.7594 проти 0.7569.

Водночас top-5 обох стратегій часто містив кілька чанків однієї статті. Наприклад, для Transformer декілька найвищих позицій належали *Language Models Can Manufacture and Scale Looped Transformers via Weight Rewriting*, а для image classification — *Active learning with MaskAL reduces annotation effort for training Mask R-CNN*. Це означає, що система ранжує фрагменти, а не унікальні статті. Тому вищий score окремого чанка ще не означає кращу якість результатів на рівні публікацій.

За цими трьома запитами Semantic іноді давав вищу схожість і зберігав межі речень, але створював більше векторів та не усував дублювання статей у top-k. Однозначно оголосити одну стратегію кращою за іншу на підставі такого невеликого тесту не можна. Для більш надійного порівняння потрібні додаткові запити, розмічені релевантні статті та метрики на кшталт Precision@5 або nDCG@5.

### 6.3. Вплив метрики L2 для нормалізованих векторів

Під час локального порівняння cosine similarity, dot product і L2 distance отримали однаковий порядок top-5. Cosine та dot product дали однакові значення, а L2 distance відрізнялася шкалою та напрямом сортування (менше значення краще). Для одиничних векторів це пояснюється формулою:

\[
\begin{aligned}
\|a-b\|^2 &= (a-b)\cdot(a-b)\\
&= \|a\|^2+\|b\|^2-2(a\cdot b)\\
&= 1+1-2\cos(a,b)\\
&= 2-2\cos(a,b).
\end{aligned}
\]

Отже, для L2-нормалізованих векторів мінімальна евклідова відстань відповідає максимальній cosine similarity. Експеримент підтвердив математичну еквівалентність ранжування у межах числової точності.

### 6.4. Обмеження Pinecone Starter і масштабування

Безкоштовний Starter зручний для навчального набору, але має обмеження на storage, кількість операцій читання й запису та egress. За тарифною сторінкою Pinecone, актуальною на дату підготовки цього README, Starter включає до 5 індексів, до 2 GB сховища, до 2 млн write units на місяць, до 1 млн read units і до 1 GB egress на місяць. Після вичерпання місячних лімітів використання блокується до початку наступного періоду або переходу на інший тариф. Ці значення можуть змінюватися, тому перед повторним запуском роботи їх потрібно звіряти з офіційною сторінкою тарифів.

Для 10 000 векторів розмірності 768 сирі float32-значення займають приблизно 30,72 MB без metadata та накладних витрат індексу. Для 10 мільйонів статей лише вектори займатимуть:

\[
10\,000\,000\times768\times4 = 30\,720\,000\,000\text{ bytes}\approx30.72\text{ GB}.
\]

На такому масштабі Starter уже не підходить. Для production-системи я б розглядав платний керований кластер або self-hosted Qdrant у відповідній інфраструктурі. Повні документи варто зберігати окремо в object storage або документній базі, а у vector database залишати embeddings та необхідні для фільтрації метадані. Індексацію потрібно виконувати батчами з checkpointing і можливістю повторного запуску. Додатково можна оцінити квантизацію, розбиття корпусу за категоріями, metadata-фільтри та hybrid retrieval. Остаточну архітектуру потрібно вибирати за виміряними recall@k, latency, вартістю й вимогами до доступності.

## Висновки

У роботі побудовано pipeline семантичного пошуку за науковими статтями arXiv: сформовано категорійно збалансовану вибірку з 10 000 статей за 2017–2026 роки, отримано нормалізовані SPECTER2 embeddings, завантажено їх у Pinecone та реалізовано пошук із metadata-фільтрами. Використання reservoir sampling із фіксованим seed дало змогу уникнути часової упередженості, яка виникла б при простому відборі перших рядків великого JSONL.

Пошукові тести показали, що якість результатів залежить від формулювання запиту та складу корпусу. Фільтрований пошук за reinforcement learning повернув профільні роботи, а пошук за deep learning — оглядові та методологічні публікації. Порівняння cosine, dot product і L2 підтвердило, що для нормалізованих векторів вони дають еквівалентне ранжування.

Експеримент із chunking показав, що sentence-aware підхід створює більше фрагментів і може давати дещо вищі score, але не має однозначної переваги на всіх запитах. Оскільки top-k може містити декілька чанків однієї статті, у майбутньому доцільно додати дедуплікацію або групування за arXiv ID. Додаткова реалізація BM25 + RRF показала, як лексичний та семантичний пошук можуть доповнювати один одного, особливо коли одна й та сама стаття отримує високі позиції в обох списках.

Загалом реалізовано базову систему пошуку та проаналізовано її поведінку на фактичних запитах. Для формальної оцінки якості потрібен окремий набір запитів із розміченими релевантними документами та вимірювання Precision@k, Recall@k, MRR або nDCG.

## Джерела

1. [arXiv Dataset — Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv) — вихідні метадані наукових статей.
2. [allenai/specter2_base — Hugging Face](https://huggingface.co/allenai/specter2_base) — призначення SPECTER2, формати задач, приклад використання adapters та CLS pooling.
3. [AllenAI SPECTER2 — GitHub](https://github.com/allenai/SPECTER2) — реалізація та інструкції з використання моделі.
4. [all-MiniLM-L6-v2 — Hugging Face](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) — модель загального призначення для sentence та paragraph embeddings.
5. [Pinecone Pricing](https://www.pinecone.io/pricing/) — тарифи та ліміти Pinecone.
6. [Qdrant Installation and Deployment](https://qdrant.tech/documentation/install/) — варіанти розгортання Qdrant.
7. [Qdrant GitHub](https://github.com/qdrant/qdrant) — вихідний код і ліцензія Qdrant.
8. [ChromaDB documentation](https://docs.trychroma.com/) та [Chroma GitHub](https://github.com/chroma-core/chroma) — локальний режим, серверне розгортання й ліцензія Chroma.
9. [Chroma Cloud wind-down announcement](https://www.trychroma.com/cloud-wind-down) — повідомлення щодо припинення роботи hosted Chroma Cloud.
10. [Kaggle API credentials](https://github.com/Kaggle/kaggle-api#api-credentials) — налаштування доступу до датасету.
