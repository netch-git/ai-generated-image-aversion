# 研究テーマ提案シート：なぜ人はAIが描いた画像を嫌うのか？（失望するのか）

* **ID**: `002`
* **作成日**: 2026年12月20日
* **ステータス**: `candidate`
* **前提条件**: **追加アンケート・独自実験は不要**（メタ分析構造方程式モデリング＋公開実験生データ再解析＋大規模AI画像評価オープンデータ解析）
* **基本ルール**: [`netch-git/paper-template`](https://github.com/netch-git/paper-template) 準拠

---

## 1. 仮タイトルと投稿候補ジャーナル

* **仮タイトル（日本語）**：なぜ人はAI生成画像に失望するのか？―視覚的違和感と帰属バイアスを分解するメタ分析構造方程式モデリング（MASEM）および大規模公開データ統合解析―
* **仮タイトル（英語）**：*Why Do People Dislike AI-Generated Images? Decomposing Perceptual Artifacts and Attribution-Driven Disappointment via Meta-Analytic Structural Equation Modeling and Large-Scale Open Preference Data*

### 投稿候補ジャーナル（3誌）

| ジャーナル名（出版社） | 方法論・スコープ適合性 | 出版形態・APC目安（2026年時点） |
| :--- | :--- | :--- |
| **Computers in Human Behavior**（Elsevier / Q1, CiteScore 22.6） | AIアート嫌悪の重要論文（Millet et al., 2023等）の主要発表先。人間と生成AIの心理メカニズムを扱うMASEM・公開データ統合研究との適合性が極めて高い。 | 購読型（無料）選択可。Hybrid OA選択時：約 USD 4,840 |
| **Psychology of Aesthetics, Creativity, and the Arts**（APA / Q1, IF 3.0） | 実証美学の旗艦誌。先行メタ分析（de Rooij, 2025）が掲載された場であり、その理論的発展として直接対話できる。Registered Reports対応。 | 購読型（無料）選択可。Hybrid OA選択時：約 USD 1,800〜3,500 |
| **International Journal of Human-Computer Studies**（Elsevier / Q1–Q2, h-index 217） | HCI・認知工学の中核誌。心理学メタ分析とコンピュータビジョン系の人間評価データ（RichHF-18K等）を橋渡しする学際デザインが高評価。 | 購読型（無料）選択可。Hybrid OA選択時：約 USD 3,000〜3,510 |

---

## 2. 新規性・リサーチギャップ、RQ・仮説モデル

### リサーチギャップと新規性
2025年末にAIアートへの負のバイアスを統合検証した初のメタ分析（de Rooij, 2025）が公表されたが、以下の3つのギャップが残っている。

1. **「なぜ失望するのか」という競合メカニズムの未分解**：知覚努力の欠如、人間中心主義的脅威（創造性・畏敬の低下）、物語性・意図の欠如、倫理・著作権への反感のどれが最大の媒介要因かが統計的に比較されていない。
2. **「見て嫌う（ボトムアップ）」と「知って失望する（トップダウン）」の未分離**：ブラインド条件ではAI画像が好まれる例（Grassini & Koivisto, 2024）がある一方、実世界のAI画像には破綻（artifacts）やプロンプト不整合による違和感も存在する。心理学の実験データとML系の大規模人間評価データを統合した研究は皆無。
3. **公開マイクロデータ（IPD）と最新世代モデルの未反映**：先行メタ分析は2024年までの集計値に限定されており、公開生データを用いた「鑑賞者特性 × 刺激特性」の交叉変量解析が行われていない。

### リサーチクエスチョン（RQ）
* **RQ1（トップダウン経路の競合検証）**：AIラベルによる評価低下のうち、「知覚努力の欠如」「人間中心主義的脅威」「物語性・感情意図の欠如」はそれぞれどれだけの間接効果を占めるか。
* **RQ2（評価次元の非対称性）**：AIと知ることによる評価低下は、「感覚的好感度（Liking / Beauty）」より「意味・価値評価（Profundity / Worth）」で有意に大きいか。事前ラベル提示と事後ネタバレ開示で失望幅は異なるか。
* **RQ3（ボトムアップ経路の定量化）**：AI生成と知っている状況下での低評価を規定する最大要因は、「局所的な視覚破綻（artifacts）」「意図との不一致（misalignment）」「美的品質の低さ」のどれか。

### 仮説モデル（二重経路・失望モデル）
* **H1（トップダウン媒介）**：AIラベルから総合評価への負の効果は、主に知覚努力（Perceived Effort）と創造性・人間性知覚（Anthropocentric Creativity / Authenticity）を介して間接的に生じる。
* **H2（感覚 vs. 価値の乖離）**：AIラベルの負の効果量は、感覚的評価（Beauty / Liking）よりも、社会的・意味的評価（Worth / Profundity / 芸術性認定）で有意に大きい。
* **H3（鑑賞者特性による調整）**：公開IPDにおいて、創造的アイデンティティが高い・開放性が高い・年齢が高い鑑賞者ほど、AI帰属に伴う失望勾配が急峻になる。
* **H4（ボトムアップ破綻の非線形ペナルティ）**：RichHF-18Kにおいて、`artifact_score` と `misalignment_score` は `aesthetics_score` を統制しても総合評価を強く押し下げ、特に人物・具象モチーフでペナルティが増幅する。

---

## 3. 実在確認済みのオープンデータ

| データセット名（提供機関） | 公式URL | 収録規模・主要変数 |
| :--- | :--- | :--- |
| **RichHF-18K Dataset**（Google Research / CVPR 2024） | https://github.com/google-research-datasets/richhf-18k （対応画像：https://huggingface.co/datasets/yuvalkirstain/pickapic_v1 ） | 17,760枚のAI生成画像に対する `aesthetics_score`, `artifact_score`, `misalignment_score`, `overall_score`, `artifact_map` |
| **ImageRewardDB**（THUDM / NeurIPS 2023） | https://huggingface.co/datasets/zai-org/ImageRewardDB （リポジトリ：https://github.com/THUDM/ImageReward ） | 約137,000件の専門家によるAI生成画像評価・ペアワイズ選好・忠実度・無害性スコア |
| **Bellaiche et al. (2023) 公開データ**（OSF） | https://osf.io/cgw8v/ | 全刺激画像＋Study 1/2生データ（Liking, Beauty, Profundity, Worth, Effort, Story, Emotion, Time to create, AI態度） |
| **Pew Research Center ATP**（補助ベンチマーク） | https://www.pewresearch.org/american-trends-panel-datasets/ | AI関連ウェーブの全国代表標本（年齢層別のAI態度・懸念ベンチマーク、無料登録で取得可） |

---

## 4. PRISMA 2020 準拠のメタ分析検索設計

* **対象データベース**：Web of Science Core Collection、Scopus、PsycINFO（APA PsycNet）、ACM Digital Library、PsyArXiv / arXiv。
* **検索式（Title / Abstract / Keywords）**：
  ```text
  ("AI-generated art*" OR "AI art*" OR "AI-generated image*" OR "artificial intelligence art*" OR "generative AI" OR "computer-generated art*" OR "text-to-image")
  AND
  ("aesthetic*" OR "liking" OR "beauty" OR "preference*" OR "aversion" OR "bias" OR "devaluation" OR "disappointment" OR "creativity" OR "authenticity" OR "awe")
  AND
  ("human-made" OR "human-created" OR "human artist*" OR "label*" OR "authorship" OR "source attribution")
  ```
* **採択基準**：2017〜2026年公表で、視覚画像の人間評価実験または調査を含み、AIラベル vs. 人間ラベルの比較効果量（Hedges' g算出可能値）または相関行列 R を報告する研究。テキスト・音楽・動画のみの研究や自動評価のみのML研究は除外。

---

## 5. 再現可能な統計解析プロトコル

* **Study 1（多層メタ分析 ＆ MASEM）**：R（`metafor`, `metaSEM`, `clubSandwich`）。Hedges' g を3水準ランダム効果モデル＋CR2補正で統合し、**TSSEM（Two-Stage SEM）** で「AIラベル → 努力・創造性・物語性 → 感覚評価・価値評価」の並列媒介パスと95%尤度ベース信頼区間を推定。
* **Study 2（公開IPD 1段階統合解析）**：OSF等の生データを z 標準化して統合し、**交叉変量効果モデル**（参加者・刺激画像・研究のランダム効果）で個人特性 × AIラベルの交互作用を検証。
* **Study 3（RichHF-18K / ImageRewardDB 解析）**：`overall_score` に対する `aesthetics_score`, `artifact_score`, `misalignment_score` の重回帰・非線形GAMと **Shapley値（LMG法）** による相対重要度分解を実施。

---

## 6. 実在を裏取りした主要先行研究（5件・APA第7版）

1. Bellaiche, L., Shahi, R., Turpin, M. H., Ragnhildstveit, A., Sprockett, S., Barr, N., Christensen, A., & Seli, P. (2023). Humans versus AI: Whether and why we prefer human-created compared to AI-created artwork. *Cognitive Research: Principles and Implications*, 8(1), Article 42. https://doi.org/10.1186/s41235-023-00499-6
2. de Rooij, A. (2025). Bias against artificial intelligence in visual art: A meta-analysis. *Psychology of Aesthetics, Creativity, and the Arts*. Advance online publication. https://doi.org/10.1037/aca0000833
3. Grassini, S., & Koivisto, M. (2024). Understanding how personality traits, experiences, and attitudes shape negative bias toward AI-generated artworks. *Scientific Reports*, 14(1), Article 4113. https://doi.org/10.1038/s41598-024-54294-4
4. Horton Jr., C. B., White, M. W., & Iyengar, S. S. (2023). Bias against AI art can enhance perceptions of human creativity. *Scientific Reports*, 13(1), Article 19001. https://doi.org/10.1038/s41598-023-45202-3
5. Millet, K., Buehler, F., Du, G., & Kokkoris, M. D. (2023). Defending humankind: Anthropocentric bias in the appreciation of AI art. *Computers in Human Behavior*, 143, Article 107707. https://doi.org/10.1016/j.chb.2023.107707

---

## 7. 想定される査読者の指摘と事前対策

| 想定される指摘 | 事前対策 |
| :--- | :--- |
| **de Rooij (2025) との違いは何か？** | (1) TSSEMによる媒介メカニズムの競合検証、(2) OSF公開生データ（IPD）による個人差交互作用の再解析、(3) RichHF-18K等によるボトムアップ視覚破綻経路との比較統合、の3点の質的飛躍を冒頭に対照表で明示。 |
| **MASEMの相関行列の欠損過多** | セルあたり k < 5 となる変数は無理に統合せず主モデル・拡張モデルに分け、カバレッジ表（k と総 N）およびIPD相関行列による感度分析を提示。 |
| **芸術実験と一般画像評価データの文脈差** | RichHF-18K のプロンプトを「アート・絵画・イラスト系」と「写実・商業デザイン系」に層別解析し、文脈差そのものを知見として報告。 |
| **「嫌う」と「失望する」の概念混同** | 事前ラベルによる低評価＝事前的帰属バイアス、高評価後や高品質期待下でのネタバレ・破綻発見による落差＝期待不一致型失望、と操作的に定義して分離。 |

---

## 8. 今週着手できる3ステップ

- [ ] **ステップ1**：Bellaiche et al. (2023) のOSF生データと RichHF-18K（17,760件）を取得し、Pythonでボトムアップ要因のShapley分散分解をパイロット実行
- [ ] **ステップ2**：de Rooij (2025) の収録論文リストを照合した上で、主要DBから2024〜2026年の最新論文を追加検索し、相関行列・IPD公開有無にフラグ付与
- [ ] **ステップ3**：パイロット20研究で相関行列カバレッジ表を作り、R の `metaSEM` でプロトタイプを実行後、PRISMA-Pプロトコルを OSF に事前登録
