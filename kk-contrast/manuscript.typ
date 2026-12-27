#set document(title: "One Letter Changes the Route. One Colon Changes the Ranking.", author: "Talentless Studio · internal research draft",date: none)
#let ink=rgb("#132e35")
#let green=rgb("#00665c")
#let muted=rgb("#405961")
#let rust=rgb("#9b3722")
#let gray=rgb("#e9f1ee")
#let gold=rgb("#ffdb71")
#let sans="Arial"
#let bodyfont=("Times New Roman","Arial")
#let foot(body)=text(font:sans, size:8.4pt,fill:muted,body)
#let cap(body)=text(font:sans, size:8.2pt,fill:green,weight:"bold",tracking:0.04em,body)
#set page(paper:"a4",margin:(x:21mm,top:21mm,bottom:20.5mm),
  header:context [
    #cap[TALENTLESS STUDIO]#h(1fr)#foot[DIRECTIONAL RETRIEVAL  /  KAZAKH]
    #v(-2.5pt)
    #line(length:100%,stroke:0.48pt+green)
  ],
  footer:context [
    #line(length:100%,stroke:0.4pt+rgb("#b4c7c1"))
    #v(-3pt)
    #foot[Internal research draft  ·  28 December 2026  ·  AI-assisted]#h(1fr)#foot[#counter(page).display()  /  #counter(page).final().first()]
  ]
)
#set text(font:bodyfont,lang:"en",size:11.9pt,fill:ink,ligatures:true)
#set par(leading:0.65em,spacing:1.04em,justify:true)
#show link: it=>text(fill:green,it)
#show heading.where(level:1): it=>block(above:15pt,below:10pt, text(font:sans,weight:"bold",size:14pt,fill:ink,it.body))
#show heading.where(level:2): it=>block(above:13pt,below:9pt, text(font:sans,weight:"bold",size:11.1pt,fill:green,it.body))
#let title(s)=block(below:10pt,text(font:sans,size:21pt,weight:"bold",tracking:-0.022em,s))
#let kk(s)=text(font:bodyfont,lang:"kk",hyphenate:false,s)
#let clue(c)=highlight(fill:gold,extent:1.2pt,strong(c))
#let legend(s)=block(above:5pt,below:9pt,[#set par(justify:false,leading:0.26em)
#text(font:sans,size:8.9pt,fill:muted,s)])
#let panel(body)=block(width:100%,fill:gray,radius:4pt,inset:(x:13pt,y:10pt),above:8pt,below:9pt,body)
#let fmt-table(cols,cells,focus:(),size:9.6pt) = {
  set text(font:sans,size:size)
  set par(justify:false,leading:0.29em)
  table(columns:cols,stroke:none,inset:(x:6pt,y:6pt),align:(x,y)=>if x==0 {left+horizon} else {right+horizon},fill:(x,y)=> if y==0 {ink} else if y in focus {rgb("#d7ebe4")} else if calc.odd(y) {rgb("#f2f5f4")} else {none},
      ..cells.enumerate().map(((i,c))=> if i < cols.len(){text(fill:white,weight:"bold",size:8.6pt,c)} else if calc.floor(i/cols.len()) in focus {text(fill:green,weight:"bold",c)} else {c}))
}
#let ref(who,address,label) = block(above:5.4pt,below:5.4pt,[
  #set par(justify:false,leading:0.27em)
  #text(font:sans,size:9.7pt)[*#who* #link(address,label)]
])
#let space=1fr
#align(left)[
  #set par(leading:0.25em,justify:false)
  #text(font:sans,size:25.5pt,tracking:-0.035em,weight:"bold")[One Letter Changes the Route.\ One Colon Changes the Ranking.]
  #v(6pt)
  #text(font:sans,fill:green,size:12.7pt)[A controlled study of role binding in Kazakh retrieval]
]
#v(3pt)
#cap[ABSTRACT]
#v(1pt)
A route can change direction in written Kazakh when a final *н* moves from one case-marked word to another. Neither city name moves. We use this contrast to vary direction independently of how the same two search fields are serialized. After a 16-format screen, we fixed a prediction and evaluated six scoring models on 73 new name pairs. Moving one colon, while preserving letters, their order and token counts, changed the contrastive accuracy of multilingual-e5-large-instruct from 1.7% to 97.6%. With a single query the change was +34.8 points. Changing the position of the colon flipped 90.75% of paired choices. Changing the field meanings by moving н flipped 5.48%. A joint reranker with the destination field first got 0/292 paired decisions right with Kazakh labels but 290/292 with English labels on the same Kazakh passages. Removing punctuation also reversed the ranking of two related checkpoints. The one-colon gain did not replicate on unedited corpus fragments.

= 1   Two changes with very different meanings

In both requests below, the user wants to travel from Kinshasa to Mogadishu. In the two candidate reports, the destination changes. In each pair, the highlighted character is the only one that moves. The underlying model inputs contain no highlight.
#panel[
  #set par(leading:0.63em,justify:false)
  #cap[QUERIES    /    IDENTICAL FIELDS, DIFFERENT SERIALIZATION]
  #v(1pt)
  #kk[Қайдан#clue[:] Киншаса. Қайда Могадишо]\
  #kk[Қайдан Киншаса. Қайда#clue[:] Могадишо]
  #v(4pt)
  #cap[PASSAGES    /    IDENTICAL NAMES, OPPOSITE DIRECTION]
  #v(1pt)
  #kk[Жолаушы Киншаса қаласына#clue[н] Могадишо қаласына келді.]\
  #kk[Жолаушы Киншаса қаласына Могадишо қаласына#clue[н] келді.]
]
#legend[Figure 1. The first passage describes a passenger arriving in Mogadishu from Kinshasa. The second describes the opposite direction, with the goal mentioned first. These are synthetic sentences.]

Kazakh ablative and dative forms can mark source and goal in a motion construction. Here the shared noun *қала* carries case marking after a possessive ending. The spelling difference is a deletion and an insertion of Cyrillic н (U+043D). We analyze the inflected forms as wholes. The order with the goal first may sound marked. It is a control for the separation of role from mention order.

== 1.1   Why a different evaluation is useful

In pools of 64 short reports, three bi-encoders returned the right pair of cities at rank one in every trial with the common noun. Requiring the correct direction reduced the same hit rate to 56.77%. We therefore test two properties separately. A retriever should change its answer when the grammatical roles change and retain it when only the field formatting changes. Kazakh lets us vary each with one relocated character. A particularly strict control can even fix name order in the reversed query. Moving the final н from #kk[Қайдан] to #kk[Қайда] turns the first label into the goal and the second label into the origin.

#pagebreak()
#title[Design and evidence levels]
= 2   What the scorer has to recover

The task starts with two named endpoints and a known direction. For every pair of names, two frames and two name orders give four comparisons. In each comparison the documents mention the cities in the same order. The correct direction is reversed by moving the final letter between the common nouns. Every report mentions each city once. Both reports have the same word counts, character counts and length. No model is trained in this study.

#fmt-table((1.7fr,0.45fr,2.45fr),(
  [Material],[Pairs],[Role in the study],
  [First two controlled lists],[32 + 32],[Initial observation and choice of model],
  [Third list],[32],[Full vs bare fields and the 16-mask screen],
  [CLDR spellings],[73],[Fresh test of one selected colon position],
  [Unchanged corpus fragments],[71],[Exploratory transfer to 387 fragments],
))
#legend[Table 1. The four synthetic lists use distinct names. Four earlier demonstration pairs are excluded. Corpus pairs count spellings and share endpoints. They are not independent of the name dictionaries.]

*Discovery and replication.* The #link("https://bilet.railways.kz/?_locale=kz")[field labels] #kk[Қайдан] and #kk[Қайда] mean “from where” and “to where.” We devised a serialization with four optional marks. A bit is one if the corresponding mark in #kk[Қайдан: A. Қайда: B.] is present. On the third list we observed an extreme change between 1100 and 0110. We then fixed a forecast for E5-large-instruct and evaluated the same contrast on 146 other Kazakh spellings selected from Unicode CLDR 48. Sorting by a seeded digest and pairing consecutive names fixed 73 pairs before inference. This internal forecast was not externally preregistered.

== 2.1   Direct and contrastive decisions

Let $s(q,d)$ score a query and passage. Let $q_+$ request the forward direction, $q_-$ exchange the city names, and $d_+$ and $d_-$ be the corresponding passages. Define correct direct margins $x$ and $y$.

$ x = s(q_+, d_+) - s(q_+, d_-) quad y = s(q_-, d_-) - s(q_-, d_+) $

The direct measure averages the two wins. Our contrast ranks each candidate by $s(q_+,d) - s(q_-,d)$. Its forward margin is $x+y$. Its reverse margin is the same after changing which answer is correct. We therefore count it once. A positive sign can fix a direct error, and a negative sign can make both directions wrong. Subtraction requires a well-defined opposite query.

== 2.2   Estimation

Each win scores one, a tie within $10^(-9)$ scores one half and a loss scores zero. The primary endpoint is the contrastive change between colon positions in the two original frames for E5-large-instruct. Our threshold is a gain of at least 50 percentage points and a lower 95% bound above 40 points. We resample entire name pairs 10,000 times with seed 27122026. Intervals condition on selected names, wording and checkpoints. All additional masks and mechanisms are descriptive.

== 2.3   Checkpoints and scoring

E5-small, E5-base, KazEmbed-V5 and E5-large-instruct use masked mean pooling. Qwen3-Embedding-0.6B uses its last non-padding token. Bi-encoder scores are normalized dot products. BGE-reranker-v2-m3 scores pairs jointly using a raw logit. We used the prescribed prefixes, with the same English travel instruction for E5-large-instruct and Qwen. We used local, frozen, single-precision models. The archive lists the exact prompts and revisions.

#pagebreak()
#title[One sign, two fields]
= 3   A fresh test of colon placement

The first serialization puts the colon after the origin label. The second puts it after the destination label. The period between fields stays fixed. Each row uses 584 direct decisions per serialization and 292 reverse-subtracted comparisons. There are 73 resampling units.
#fmt-table((1.75fr,0.82fr,0.82fr,0.84fr,0.84fr,0.82fr),(
  [Scorer],[Direct 1],[Direct 2],[Paired 1],[Paired 2],[Δ paired],
    [E5-large-instruct],[28.9],[63.7],[1.7],[97.6],[+95.9],
  [E5-base],[50.3],[58.0],[55.5],[91.8],[+36.3],
  [KazEmbed-V5],[60.3],[54.1],[96.6],[82.2],[−14.4],
  [E5-small],[50.3],[49.0],[56.2],[18.8],[−37.3],
  [Qwen3 0.6B],[47.6],[49.0],[36.6],[41.8],[+5.1],
  [BGE reranker],[92.6],[97.4],[100.0],[100.0],[0.0],
),focus:(1,),size:9.15pt)
#legend[Table 2. Accuracies in percent. The last column is the change in percentage points with reverse subtraction. Only the first row was the primary hypothesis. Other rows are controls.]

*Primary result.* For E5-large-instruct, the number of correct paired choices rose from 5/292 to 285/292. There were 280 corrections and no regressions. The difference was +95.9 points (95% paired interval +92.8 to +98.6). The change on two further sentence frames was +93.5 points. CPU and GPU produced the same choices in both primary conditions. The relocation preserved input token multisets for every tested checkpoint.

*Direct comparison.* The effect with a single query was 28.9% versus 63.7% (difference +34.8 points, 95% interval +30.0 to +39.7). Reverse scoring magnifies some otherwise small preferences. These numbers concern paired passages. No booking system was tested.

== 3.1   The discovery grid

The full punctuation mask solved 128/128 contrasts compared with 28/128 for bare fields on the third list. In the alternative reversal of §1.1, moving н between labels while fixing name order gave only 125/256 for the full mask. We selected the colon position after the screen below. The screen is not an independent confirmation. Rounding similarities to two decimal places before subtraction reduced the 73-pair difference to 15.1 points, with over 200 ties per condition.
#panel[
  #cap[MEAN EFFECT OF ADDING EACH MARK   /   E5-LARGE-INSTRUCT]
  #v(5pt)
  #for (label, effect, n) in (("First colon",4,"+4.00"),("First period",-1.27,"−1.27"),("Second colon",68.07,"+68.07"),("Final period",13.18,"+13.18")) {
    grid(columns:(94pt,1fr,46pt),align:(left+horizon,left+horizon,right+horizon),
        text(font:sans,size:9.4pt,label),
        block(width:100%,height:8pt, fill: white,[
          #place(left+horizon,dx:if effect >= 0 {7pt} else {7pt + effect*3.5pt},rect(width:calc.abs(effect)*3.5pt,height:8pt,fill:if effect >= 0 {green} else {rust},stroke:none))
        ]),text(font:sans,size:9.2pt,weight:"bold",n))
    v(-5pt)
  }
]
#legend[Figure 2. Average percentage-point changes on the 32-pair screen, holding the other three mark choices fixed. The four marks are ordered as in the full field query.]

#pagebreak()
#title[What the result depends on]
= 4   A change of checkpoint can reverse the winner

The developer of KazEmbed-V5 identifies multilingual-e5-base as its parent. On the third set the two checkpoints saw the same input IDs across 3,456 strings under identical query and passage prefixes. Their files are distinct. A warning from the tokenizer runtime prompted this input-level check. The secondary forecast of a crossover was logged after observing the two preceding lists but before scoring this one.

#fmt-table((1.38fr,1.05fr,1.05fr,1.05fr,1.05fr),(
  [Checkpoint],[Direct full],[Direct bare],[Paired full],[Paired bare],
  [E5-base],[129 / 256],[145 / 256],[116 / 128],[100 / 128],
  [KazEmbed-V5],[129 / 256],[165 / 256],[76 / 128],[124 / 128],
))
#legend[Table 3. Full fields have both colons and both periods. Bare fields have none. This is a separate experiment from the colon relocation in Table 2.]

With subtraction, E5-base led by 31.25 points on full fields. KazEmbed-V5 led by 18.75 points on bare ones. The interaction was 50.00 points (95% interval 37.50 to 62.50). The two direct accuracies were equal on the full form. An independent CPU rerun of these cells with double-precision pooling of single-precision states preserved the choices. On 73 further pairs the full vs bare counts were 253 vs 187 for E5-base and 153 vs 277 for KazEmbed-V5. These observations do not identify which training decisions produced the difference.

== 4.1   What transfers to original passages?

We selected 387 unedited fragments from two parts of the Multidomain Kazakh Dataset. The filter required adjacent case-marked locations, motion vocabulary and both directions represented in the group. For a name pair we compare each passage with every opposite passage and average within that pair first. This selection is highly favourable to simple heuristics. The origin always appears first. An order rule is perfect. Sixty-five groups remain after treating the two names of the capital as aliases.

In the original 71 spelling groups, E5-large-instruct paired accuracy was 74.20% with full and 50.57% with bare labels. Direct accuracy differed by only 0.61 points. Moving the single colon in Kazakh fields changed the paired score from 65.5% to 61.7% (−3.8 points, 95% interval −18.0 to +10.9). Both evaluations use the article text as found.

*Unrestricted retrieval.* In the same corpus, using short case-inflected questions and averaging the three initial bi-encoders, the top passage matched both direction and endpoints in 23.24% of queries. Subtracting reverse scores across the entire collection reduced this to 6.57%. Subtraction within the first two results raised it to 30.05%. This limits the paired technique to an already relevant shortlist.

== 4.2   A candidate explanation fails a control

For a separate control we retained each article’s context and rewrote only the two endpoints. The same order now accompanied opposite directions. Full minus bare field accuracy with E5-large-instruct and subtraction rose by 70.52 points when case was on the names and 71.67 when case was on the common noun. The interaction of 1.16 points had an interval of −6.00 to +7.84. Thus the special location of the case marker alone is an insufficient explanation. Rewrites may be unnatural or inconsistent with the surrounding article.

#pagebreak()
#title[Which change moves the ranking?]
= 5   The label and the colon are separate controls

The labels themselves form a minimal pair. Moving the final н exchanges their meanings. Four presentations keep the cities in place. A row preserves the required route. A column preserves the punctuation. This additional analysis was designed after the 73-pair result.

#fmt-table((1.02fr,1.34fr,1.34fr),(
  [Intended route],[Colon after label 1],[Colon after label 2],
  [A → B],[Қайдан: A. Қайда B],[Қайдан A. Қайда: B],
  [B → A],[Қайда: A. Қайдан B],[Қайда A. Қайдан: B],
))
#legend[Table 4. The two candidates stay fixed. Changing columns should preserve the selected passage. Changing rows should reverse it. Each cell uses the same two names and signs.]

*E5-large-instruct.* With subtraction, moving the colon changed the selected passage on 530/584 horizontal edges (90.75%). Moving the letter changed it on 32/584 vertical edges (5.48%). In 249 of 292 four-cell groups, every prediction assigned the city after the colon to the destination. None followed the field meanings in all four cells. On direct scores the two flip rates were 32.36% and 4.79%. A stable preference for one document can suppress both rates. A low punctuation flip rate alone is therefore insufficient.

*Further control.* Before testing these two specific masks on 64 earlier name pairs, we forecast a gap between flip rates of at least 50 points with subtraction and 15 without. Observed gaps were 76.17 (95% interval 67.97 to 83.98) and 19.53 points (15.04 to 24.41). With a different travel instruction in Kazakh, the contrastive gap became −4.30 points (−13.28 to +4.30). Wording and language changed together. Their effects cannot be separated here.

== 5.1   A perfect score can conceal a fixed preference

We also evaluated BGE with both colons and both periods intact. All passages and city names stayed in Kazakh. Only the labels changed. For each label set we scored both possible field orders.
#fmt-table((1.75fr,0.9fr,0.9fr,0.9fr,0.9fr),(
  [Field labels],[Direct O],[Direct D],[Paired O],[Paired D],
  [Қайдан / Қайда],[97.4],[9.8],[100.0],[0.0],
[From / To],[100.0],[84.8],[100.0],[99.3],
[Откуда / Куда],[94.0],[38.2],[100.0],[26.7],
[Жөнелу қаласы / Келу қаласы],[99.8],[3.3],[100.0],[0.0],
),focus:(1,),size:9.3pt)
#legend[Table 5. Percent correct when the first field is origin (O) or destination (D). Direct columns have 584 decisions, paired columns 292 each. The paired method reverses names within each field order.]

The English comparison was specified after seeing a discrepancy on the third list and the Kazakh scores here. With the destination first, the paired English-minus-Kazakh difference was +99.3 points (95% interval +98.3 to +100.0). The direct difference was +75.0 points (57 vs 495 correct of 584). In the Kazakh short labels, paired scoring solved every origin-first case and missed every destination-first case. This is consistent with relying on the first slot. On two other frames, destination-first scores were 16/292 and 287/292 for Kazakh and English, respectively. These comparisons concern the particular labels tested.


#pagebreak()
#title[Interpretation and limits]
= 6   Which claim survives the controls?

Reversed flights appear in PAWS. NevIR uses bidirectional document preferences. Wu and Zhang’s SwitchIR studies reversal of a relational instruction and shows why a stable preference can dominate the ranking. With $R=(x+y)/2$ and $B=(x-y)/2$, both direct choices succeed exactly when $R>abs(B)$. This algebra and the underlying difficulty have clear precedents. Sensitivity to prompt formatting and punctuation has also been documented. Our narrower test varies a written cue that changes the relation alongside a held-out punctuation intervention that preserves the intended fields.

*Surface cues.* A character-count baseline can match the final н before the next word. In the field query that word names the origin. In the canonical expanded passage it names the destination. After punctuation removal, character 3–5 gram cosine with reverse subtraction solved all 256 sentence decisions and failed all 256 field decisions on the second list. This property is representation-specific. A contextual scorer can use longer spans. With a common name prefix of length $h$, the shortest span containing both the preceding marker and a distinguishing name character has length $h+3$. Other coincidences can still contribute. A dictionary of case forms solves the controlled task without learning. The supplement reports complete count formulas, long-ticket comparisons under #link("https://journals.sagepub.com/doi/10.3233/FI-2017-1553")[k-abelian equivalence] and all observed exceptions to the prefix forecast.

*Limits.* We selected names and templates, not a random sample of traffic. The single-colon forms are experimental and asymmetric. Their perceived clarity could differ. Test pairs are correlated within each template and spelling variants of a city can recur in the corpus. No independent speaker ratings are available. The archive includes blind review sheets, a scorer, exact revisions, raw scores, competing hypotheses and null results. Before submission, native readers should validate the intended roles and naturalness of each construction, including asymmetric punctuation. A change of model or production index requires a fresh evaluation.

== Selected references and resources

#ref("Wu & Zhang, 2026.","https://arxiv.org/abs/2611.15417","When Direction Matters. SwitchIR, §5.1. Preprint.")
#ref("Zhang et al., 2019.","https://aclanthology.org/N19-1131/","PAWS. Paraphrase Adversaries from Word Scrambling.")
#ref("Weller et al., 2024.","https://aclanthology.org/2024.eacl-long.139/","NevIR. Negation in neural information retrieval.")
#ref("Formento et al., 2023.","https://aclanthology.org/2023.findings-eacl.1/","Punctuation interventions in deep learning NLP systems.")
#ref("Seleznyov et al., 2025.","https://aclanthology.org/2025.findings-emnlp.1109/","When Punctuation Matters.")
#ref("Wang et al., 2024.","https://arxiv.org/abs/2402.05672","Multilingual E5 Text Embeddings. Technical report.")
#ref("Zhang et al., 2025.","https://arxiv.org/abs/2506.05176","Qwen3 Embedding. Text embedding and reranking.")
#ref("Checkpoint documentation.","https://huggingface.co/Nurlykhan/kazembed-v5","KazEmbed-V5.")
#ref("BAAI.","https://huggingface.co/BAAI/bge-reranker-v2-m3","BGE-reranker-v2-m3. Joint query–passage scorer.")
#ref("Data.","https://huggingface.co/datasets/kz-transformers/multidomain-kazakh-dataset","MDBKD, leipzig and kazakhNews. Revision 7a1fcdf.")
#ref("Unicode CLDR 48.","https://unicode.org/cldr/charts/48/summary/kk.html","Kazakh time-zone exemplar spellings.")
#ref("Kazakh National Corpus.","https://api.qazcorpus.kz/learner/","Dative and ablative in the learner grammar.")
#legend[AI assistance covered experimental design, code, analysis and drafting. No external submission, human validation or author list has been approved. All computations used fixed local checkpoints.]
