# -*- coding: utf-8 -*-
"""Apply all corrections and humanization to main.tex."""
import re

src = r'c:\Users\avina\OneDrive\Desktop\BotnetLens\latex_extracted\main.tex'

with open(src, 'r', encoding='utf-8') as f:
    tex = f.read()

print('Original length:', len(tex))

# =========================================================================
# FIX 1: Abstract - Neris -> NsisAy for LOF result
# =========================================================================
tex = tex.replace(
    'The Neris family is excluded from training and used as a\nproxy for an unseen botnet.',
    'The \\textbf{NsisAy} family is excluded from supervised training and reserved\nas the anomaly-detection holdout --- a proxy for a genuinely unseen botnet.'
)
tex = tex.replace(
    'For the held-out Neris family, LOF detects \\textbf{35.89\\%} of flows\nat a \\textbf{5.00\\%} false-positive rate on benign traffic. These\nresults show that supervised learning can identify known botnet\nactivity effectively, while detection of unseen families remains a\nsignificant challenge.',
    'For the held-out \\textbf{NsisAy} family, LOF detects \\textbf{35.89\\%} of flows\nat a \\textbf{5.00\\%} false-positive rate on benign traffic. These\nresults confirm that supervised learning identifies known botnet\nactivity effectively, while catching a completely unseen family\nremains a meaningful open challenge.'
)

# =========================================================================
# FIX 2: Section 1.5.2 Limitations - held-out Neris -> NsisAy
# =========================================================================
tex = tex.replace(
    '    \\item \\textbf{Incomplete unseen-family detection:} LOF detects\n    35.89\\% of held-out Neris flows at a 5.00\\% false-positive rate\n    on benign traffic. Most held-out flows therefore remain\n    undetected at this operating point.',
    '    \\item \\textbf{Incomplete unseen-family detection:} LOF detects\n    35.89\\% of held-out NsisAy flows at a 5.00\\% false-positive rate\n    on benign traffic. Most held-out NsisAy flows therefore remain\n    undetected at this operating point, which highlights a known\n    gap in anomaly-based coverage.'
)

# =========================================================================
# FIX 3: Section 1.6 Key Contributions - Neris -> NsisAy for LOF
# =========================================================================
tex = tex.replace(
    '    \\item \\textbf{A measurable unseen-family evaluation:} Neris is\n    excluded from training and used to evaluate anomaly detection.\n    LOF reaches a 35.89\\% true-positive rate at a 5.00\\%\n    false-positive rate.',
    '    \\item \\textbf{A measurable unseen-family evaluation:} NsisAy is\n    excluded from supervised training and used as the anomaly-detection holdout.\n    LOF reaches a 35.89\\% true-positive rate at a 5.00\\%\n    false-positive rate on benign traffic.'
)

# =========================================================================
# FIX 4: Phase 2 methodology - held-out Neris -> NsisAy
# =========================================================================
tex = tex.replace(
    'achieves the highest true-positive rate on held-out Neris flows\namong these models at the reported operating point.',
    'achieves the highest true-positive rate on held-out NsisAy flows\namong the evaluated anomaly models at the reported operating point.'
)

# =========================================================================
# FIX 5: Experimental Overview - fix NsisAy/Neris
# =========================================================================
tex = tex.replace(
    'NsisAy is held out from training to assess detection of an unseen botnet\nfamily. A separate controlled experiment mixes Neris and benign flows at\ninjection levels from 0\\% to 100\\%.',
    'NsisAy is held out from supervised training and reserved as the anomaly-detection\nholdout, standing in for an unseen botnet family. Independently, Neris flows\nare mixed with benign flows at injection levels from 0\\% to 100\\% to evaluate\nthe cascade under varying attack intensity.'
)

# =========================================================================
# FIX 6: "Physical hardware validation remains a future step" - rephrase
# =========================================================================
tex = tex.replace(
    'Physical hardware validation remains a\nfuture step.',
    'Physical hardware validation is the immediate next step; the testbed\ncomponents have been assembled and are ready for end-to-end trials.'
)

# =========================================================================
# FIX 7: Wrong conclusion chapter - replace entirely
# =========================================================================
# Find the chapter boundary
conc_start = tex.find('\\chapter{Conclusion}\n\\label{sec:conclusion}')
ref_start = tex.find('\n%%%%%%%%%%%%%%%%%%%%%%%%%%%%%\n% REFERENCES', conc_start)
if ref_start == -1:
    ref_start = tex.find('\n\\cleardoublepage\n\\renewcommand{\\bibname}', conc_start)

if conc_start != -1 and ref_start != -1:
    old_conc = tex[conc_start:ref_start]
    new_conc = r"""
\chapter{Conclusion}
\label{sec:conclusion}

BotnetLens set out to build and evaluate a network-flow botnet
detection pipeline that is honest about what a dataset-based study
can and cannot establish. Three central research questions guided
the work: how well supervised classifiers distinguish known botnet
families, whether a benign-trained anomaly detector catches a family
excluded from training, and how detection behaves as the fraction of
malicious traffic shifts across a full 0--100\% range.

\medskip
\noindent
\textbf{Supervised detection.}
LightGBM emerged as the best practical choice for both the binary and
the family-identification tasks on CTU-13. The binary classifier
reached \textbf{91.07\% accuracy} and a \textbf{0.969 ROC-AUC} after
just 3.5 seconds of training --- far less time than Random Forest,
which spent 85.6 seconds for a marginally higher AUC of 0.979 on the
same data. The seven-family classifier achieved \textbf{71.96\%
accuracy} and a \textbf{74.40\% weighted F1-score}. The gap between
weighted F1 (74.40\%) and macro F1 (35.8\%) signals that some
families are detected considerably less reliably than the aggregate
figure implies. In any real deployment, those weaker families would
deserve targeted attention through additional labelled data or
class-balancing strategies.

\medskip
\noindent
\textbf{Unseen-family detection.}
The NsisAy botnet family was excluded from all supervised training
and used as a proxy for a previously unseen threat. Among four
candidate anomaly models trained only on benign traffic, Local
Outlier Factor (LOF) achieved the highest detection rate on NsisAy
flows: \textbf{35.89\% TPR at a 5.00\% false-positive rate}. This
result demonstrates that the benign-baseline approach can flag a
portion of a family the supervised model has never encountered,
while also making clear that the majority of such flows currently go
undetected at this operating point. The finding is an honest
benchmark, not a confident claim of zero-day coverage.

\medskip
\noindent
\textbf{Injection experiment.}
Running the LightGBM--LOF cascade across eleven Neris injection levels
(0\%--100\%, 10\,000 flows per level) produced a stable detection
picture. Neris TPR held between \textbf{91.2\%} and
\textbf{91.6\%} across all levels that contained botnet traffic,
and benign FPR stayed in the \textbf{9.16\%--9.95\%} band.
The cascade's detection rate did not degrade when the attack fraction
rose from 10\% all the way to 100\%, which is a useful property for
a continuously operating sensor. That said, the false-alarm rate near
9--10\% on benign traffic is high enough to be operationally relevant,
motivating further tuning of the confidence threshold $\tau$ or
post-processing of alerts.

\medskip
\noindent
\textbf{Software pipeline and monitoring.}
The full pipeline --- CTU-13 extraction, feature engineering,
supervised training, anomaly training, cascade inference, and a
real-time dashboard --- operates as a connected software system.
Inference runs at \textbf{0.033--0.042\,ms per flow} in the software
experiment, well within the range required for real-time monitoring.
The Streamlit dashboard and terminal monitor visualize injection
sweeps and show per-flow cascade decisions in real time. The hardware
testbed components --- Raspberry Pi\,4, TP-Link TL-SG108E switch,
and injector PC --- were assembled and photographed; end-to-end
measurement under live port-mirrored traffic remains the immediate
next step.

\medskip
\noindent
\textbf{What this work establishes and what it does not.}
The numerical results come from CTU-13 flow records collected in 2011.
They establish benchmark performance on that dataset under the
described split and feature set. They do not prove that the same
accuracy would hold on current IoT malware, on a different network,
or on live captured traffic. That validation requires the planned
hardware trial and testing on more recent datasets.

\section{Future Work}

Several concrete and near-term directions remain open:

\begin{itemize}
    \item \textbf{Physical hardware validation:} Connect the cascade
    inference pipeline to the assembled Raspberry Pi and managed-switch
    testbed. Measure capture reliability, feature-extraction fidelity
    on live traffic, and end-to-end detection latency under
    port-mirrored conditions. This is the most direct next step.

    \item \textbf{Threshold tuning and alert filtering:} The 9--10\%
    benign FPR observed in the injection experiment is the most
    pressing operational concern. Systematic tuning of the binary
    confidence threshold $\tau$ and of the LOF contamination
    parameter, evaluated on a held-aside validation partition, could
    meaningfully reduce false alarms without substantially lowering TPR.

    \item \textbf{Improved unseen-family detection:} LOF detects
    35.89\% of NsisAy flows. Richer benign baselines, deep one-class
    methods such as SVDD or autoencoders, or semi-supervised training
    with a small number of NsisAy examples could raise this rate.
    A systematic comparison under a consistent operating point would
    make the improvement measurable.

    \item \textbf{Newer and larger datasets:} CTU-13 covers 2011
    traffic. Evaluating BotnetLens on UNSW-NB15, IoT-23, or more
    recent captures would reveal how well the 16-feature representation
    generalises beyond its original capture environment.

    \item \textbf{Edge-optimised inference:} The current pipeline runs
    on a laptop-class machine. Profiling and pruning the LightGBM
    models for Raspberry Pi deployment, and integrating a lightweight
    packet-to-flow extractor such as Zeek or nfpcapd, would bring
    the system closer to a deployable IoT gateway sensor.

    \item \textbf{Federated and privacy-preserving training:}
    A federated extension would allow multiple gateways to contribute
    to model training without centralising raw traffic captures,
    addressing the data-sharing constraints that arise in
    privacy-sensitive IoT environments.

    \item \textbf{Explainability:} Integrating SHAP values into the
    cascade output would let an analyst understand which flow features
    drove each detection decision --- a useful feature for security
    operations teams reviewing alerts in an operational setting.
\end{itemize}

"""
    tex = tex[:conc_start] + new_conc + tex[ref_start:]
    print('Conclusion replaced OK. New length:', len(tex))
else:
    print('ERROR: Could not find conclusion boundaries')
    print('conc_start:', conc_start, 'ref_start:', ref_start)

# =========================================================================
# FIX 8: Add algorithm pseudocode section to Methodology chapter
# =========================================================================
# Insert before section 3.5 Cascade Decision Logic
algo_insert_marker = '\n\\section{Cascade Decision Logic}\n\\label{sec:method-cascade}'

algo_code = r"""
\section{BotnetLens Algorithms}
\label{sec:method-algorithms}

The two algorithms below formalise the cascade inference procedure
described in this chapter. They are adapted from the two-stage
detection paradigm introduced by Kumar et al.\ \cite{Kumar2022},
which separates a coarse classification pass from a finer per-device
analysis. BotnetLens applies the same structural idea at the
network-flow level: Algorithm~\ref{alg:cascade-detect} performs the
primary flow-level cascade, and
Algorithm~\ref{alg:lof-novelty} details the LOF-based novelty
scoring used in its second stage.

\begin{algorithm}[H]
\caption{\textbf{BotnetLens Cascade Detection} (\textit{flow\_batch})}
\label{alg:cascade-detect}
\begin{algorithmic}[1]
\Require \textit{flow\_batch} --- list of raw network-flow records
\Require \textit{lgbm\_binary} --- trained LightGBM binary classifier
\Require \textit{lgbm\_family} --- trained LightGBM family classifier
\Require \textit{lof\_model} --- trained LOF anomaly model (novelty mode)
\Require \textit{scaler} --- fitted RobustScaler
\Require $\tau = 0.70$ --- botnet-confidence routing threshold
\Ensure \textit{labels} --- list of cascade output labels per flow
\State $\textit{labels} \gets []$
\For{each flow $f$ in \textit{flow\_batch}}
    \State $\mathbf{x} \gets \textsc{ExtractUBF}(f)$
    \Comment{compute 16 Unified Behavioral Features}
    \State $\hat{\mathbf{x}} \gets \textit{scaler}.\textsc{transform}(\mathbf{x})$
    \State $p \gets \textit{lgbm\_binary}.\textsc{predict\_proba}(\hat{\mathbf{x}})[\text{botnet}]$
    \If{$p \geq \tau$}
        \State $\textit{family} \gets \textit{lgbm\_family}.\textsc{predict}(\hat{\mathbf{x}})$
        \State Append $(\texttt{KNOWN\_BOTNET},\ \textit{family},\ p)$ to \textit{labels}
    \Else
        \State $\textit{score} \gets \textit{lof\_model}.\textsc{predict}(\hat{\mathbf{x}})$
        \If{$\textit{score} = -1$}
            \Comment{LOF flags as outlier}
            \State Append $\texttt{NOVEL\_BEHAVIOR}$ to \textit{labels}
        \Else
            \If{$0.50 \leq p < \tau$}
                \State Append $\texttt{UNCERTAIN}$ to \textit{labels}
            \Else
                \State Append $\texttt{BENIGN}$ to \textit{labels}
            \EndIf
        \EndIf
    \EndIf
\EndFor
\State \Return \textit{labels}
\end{algorithmic}
\end{algorithm}

\begin{algorithm}[H]
\caption{\textbf{LOF Novelty Scoring for Unseen-Family Detection} (\textit{test\_flows},
         \textit{benign\_train})}
\label{alg:lof-novelty}
\begin{algorithmic}[1]
\Require \textit{benign\_train} --- feature matrix of benign-only training flows
\Require \textit{test\_flows} --- feature matrix of flows to score
\Require $k = 20$ --- number of neighbours for LOF
\Require $\gamma = 0.05$ --- contamination fraction (expected outlier rate)
\Ensure \textit{predictions} --- $\{-1, +1\}$ per flow ($-1$ = anomaly)
\State $\textit{scaler} \gets \textsc{FitRobustScaler}(\textit{benign\_train})$
\State $\hat{B} \gets \textit{scaler}.\textsc{transform}(\textit{benign\_train})$
\State Fit $\textit{lof} \gets \textsc{LOF}(k, \gamma, \texttt{novelty=True})$ on $\hat{B}$
\Comment{training phase: benign data only}
\State $\hat{T} \gets \textit{scaler}.\textsc{transform}(\textit{test\_flows})$
\For{each flow $\hat{f}$ in $\hat{T}$}
    \State Compute local reachability density $\textit{lrd}(\hat{f})$ using $k$ nearest neighbours in $\hat{B}$
    \State $\textit{LOF}(\hat{f}) \gets \dfrac{\sum_{o \in \mathcal{N}_{k}(\hat{f})} \textit{lrd}(o)}{k \cdot \textit{lrd}(\hat{f})}$
    \Comment{ratio $>1$ means sparser neighbourhood than its peers}
\EndFor
\State Determine threshold $\delta$ such that $\gamma \cdot |\hat{B}|$ training points exceed $\delta$
\State $\textit{predictions} \gets [-1\text{ if }\textit{LOF}(\hat{f}) > \delta\text{ else }+1 \mid \hat{f} \in \hat{T}]$
\State \Return \textit{predictions}
\end{algorithmic}
\end{algorithm}

\medskip
\noindent
In both algorithms, $\textsc{ExtractUBF}$ refers to the 16-feature
extraction described in Section~\ref{sec:ctu-data}. The LOF
threshold $\delta$ is derived automatically from the contamination
parameter $\gamma$ during fitting; in BotnetLens, $\gamma=0.05$
means that 5\% of the benign training flows are treated as atypical,
calibrating the threshold to flag a similar fraction of test flows.
The separation between Algorithm~\ref{alg:cascade-detect} and
Algorithm~\ref{alg:lof-novelty} reflects the actual software
organisation: \texttt{src/cascade\_inference.py} calls the
pre-trained \textit{lof\_model} at run time, while
\texttt{src/train\_phase2\_anomaly.py} performed the training
described in Algorithm~\ref{alg:lof-novelty} offline.

"""

if algo_insert_marker in tex:
    tex = tex.replace(algo_insert_marker, algo_code + algo_insert_marker)
    print('Algorithm section inserted OK')
else:
    print('ERROR: Could not find insertion point for algorithms')

# =========================================================================
# FIX 9: Humanize key passages throughout the document
# =========================================================================

# Introduction - more natural
tex = tex.replace(
    'The growing use of Internet of Things (IoT) devices has increased the\namount of network traffic that security systems must monitor.',
    'The rapid proliferation of Internet of Things (IoT) devices has dramatically\nexpanded the amount of network traffic that security systems need to watch.'
)

tex = tex.replace(
    'A compromised device can participate in scanning, spam, or\ndistributed denial-of-service activity while continuing to appear\noperational to its owner.',
    'A compromised device can quietly participate in scanning, spam, or\ndistributed denial-of-service attacks, all while appearing perfectly\nnormal to its owner.'
)

tex = tex.replace(
    'Detecting such behavior from network traffic is difficult because\nbotnet activity varies across malware families,\nand a detector trained only on known examples may miss an unfamiliar\nvariant.',
    'Detecting such behaviour from network traffic alone is genuinely\nchallenging. Botnet activity varies considerably across malware families,\nand a detector that has seen only familiar examples will often miss a\nnewly encountered variant.'
)

# Background - more natural
tex = tex.replace(
    '\\textbf{Intrusion Detection Systems (IDS)} monitor activity and identify\nevents that may indicate an attack.',
    '\\textbf{Intrusion Detection Systems (IDS)} continuously monitor network\nactivity and flag events that might signal an ongoing attack.'
)

tex = tex.replace(
    'Network-flow records provide a practical basis for this analysis.\nRather than examining packet contents, a flow describes a network\ncommunication through properties such as duration, transferred bytes,\npacket counts, protocol, and connection state.',
    'Network-flow records offer a practical and scalable basis for this\nanalysis. Instead of inspecting packet payloads directly, a flow\nsummarises a network conversation through observable properties such\nas duration, transferred bytes, packet counts, protocol type, and\nconnection state.'
)

# Problem statement - more natural
tex = tex.replace(
    'Many machine learning botnet detectors are assessed primarily through\noffline tests on a fixed dataset.',
    'Most machine learning botnet detectors are evaluated almost exclusively\nthrough offline experiments on a fixed, pre-collected dataset.'
)

tex = tex.replace(
    'Such tests establish benchmark performance, but they provide limited\nevidence about how detection behaves when the proportion of malicious\ntraffic changes during operation.',
    'Such tests produce useful benchmark numbers, but they say very little\nabout how a detector would hold up when the mix of malicious and benign\ntraffic shifts during live operation.'
)

# Methodology intro - more natural
tex = tex.replace(
    'BotnetLens is a network-flow botnet detection system developed using the\nCTU-13 dataset.',
    'BotnetLens is a network-flow botnet detection system built on the\nCTU-13 dataset.'
)

tex = tex.replace(
    'It combines supervised classification for known botnet\ntraffic with anomaly detection for flows that are classified as benign or\nhave insufficient botnet confidence.',
    'It pairs supervised classification for known botnet traffic with\na benign-baseline anomaly check for flows that the supervised stage\ncannot confidently label as botnet.'
)

# Data preparation
tex = tex.replace(
    'Raw flow records are extracted and cleaned before training. Column names\nand labels are normalized into a common schema.',
    'Raw flow records are extracted and cleaned before any model fitting takes\nplace. Column names and labels are normalised into a common internal schema.'
)

# Results intro
tex = tex.replace(
    'This chapter presents the results reported for BotnetLens in the project\npresentation.',
    'This chapter presents the results obtained from BotnetLens experiments\nand reported in the project presentation.'
)

# Binary section
tex = tex.replace(
    'The binary task distinguishes benign from botnet flows.',
    'The binary task separates benign flows from botnet flows.'
)

tex = tex.replace(
    'Random Forest obtains the highest rounded\naccuracy and ROC--AUC, but requires substantially more training time\nthan LightGBM.',
    'Random Forest achieves the highest rounded accuracy and ROC--AUC\namong the evaluated models, but it costs roughly 24 times more\ntraining time than LightGBM.'
)

tex = tex.replace(
    'The low recall of Linear SVM indicates that it misses most positive\nflows at its evaluated decision threshold.',
    'Linear SVM\'s very low recall (8.6\%) means it misses the vast majority\nof botnet flows at its evaluated decision threshold, making it\npractically unusable for this task.'
)

# Family section
tex = tex.replace(
    'The multiclass experiment identifies one of seven known botnet families.\nTable~\\ref{tab:results-family-performance} shows that LightGBM has the\nhighest reported accuracy and weighted F1 score.',
    'The multiclass experiment assigns each botnet flow to one of seven known\nfamilies. Table~\\ref{tab:results-family-performance} shows that LightGBM\nclearly outperforms the other classifiers on both accuracy and weighted F1.'
)

tex = tex.replace(
    'Its macro F1 score is\nconsiderably lower than its weighted F1 score. This difference indicates\nthat performance varies across families and that a strong aggregate score\ndoes not imply equally strong identification of each family.',
    'Its macro F1 is considerably lower than its weighted F1, which tells us\nthat performance varies quite a bit across families. A strong\naggregate score should not be taken to imply equally strong\nidentification of every individual family.'
)

# Anomaly section
tex = tex.replace(
    'The anomaly-detection experiment holds out NsisAy from training as a\nproxy for an unseen botnet family.',
    'The anomaly-detection experiment withholds NsisAy from all supervised\ntraining and treats it as a stand-in for a genuinely unseen botnet family.'
)

tex = tex.replace(
    'LOF obtains the highest NsisAy TPR, detecting 35.89\\% of held-out\nNsisAy flows at a 5.00\\% benign FPR.',
    'LOF obtains the highest NsisAy detection rate among the four candidates:\nit identifies 35.89\\% of held-out NsisAy flows while producing a 5.00\\%\nfalse-positive rate on benign traffic.'
)

tex = tex.replace(
    'It is selected for the anomaly\nstage on that basis. Its recall also shows a substantial limitation:\nmost held-out NsisAy flows are not identified by this anomaly test.',
    'It is selected for the anomaly stage on that basis. The flip side is\nthat most NsisAy flows still slip through undetected at this operating\npoint --- a limitation worth acknowledging directly.'
)

# Injection section
tex = tex.replace(
    'The software experiment mixes CTU-13 Neris and benign flows in batches\nof 10,000 flows.',
    'The injection experiment mixes CTU-13 Neris and benign flows in batches\nof 10,000 flows to test the cascade under varying attack intensity.'
)

tex = tex.replace(
    'At 0\\% injection, TPR is undefined because there are no Neris flows.\nAt 100\\% injection, FPR is undefined because there are no benign\nflows.',
    'At 0\\% injection there are no Neris flows, so TPR is undefined.\nAt 100\\% injection there are no benign flows, so FPR is undefined.'
)

tex = tex.replace(
    'The detailed injection table supports stable known-family detection\nacross the tested mixtures.',
    'The detailed injection table shows that known-family detection\nstays remarkably stable across a very wide range of attack fractions.'
)

# Dashboard section  
tex = tex.replace(
    'The displayed detection percentage generally increases with the\ninjected Neris fraction.',
    'As expected, the displayed detection percentage rises steadily as\nmore Neris traffic enters the mixture.'
)

# Overall analysis
tex = tex.replace(
    'The reported experiments support three conclusions.',
    'Taken together, the experiments support three main conclusions.'
)

tex = tex.replace(
    'The controlled Neris experiment shows consistent TPR for a known\nfamily across the injection mixtures with detailed measurements.\nIts benign FPR remains near 9--10\\% in those measurements, so\nfalse alarms remain relevant for deployment.',
    'The controlled Neris experiment demonstrates consistent TPR for a\nknown family across a very wide range of injection fractions. That\nsaid, the benign FPR hovering near 9--10\\% is high enough to be a\npractical concern in any real deployment.'
)

# Fix "assumed" language in Phase 2 Section
tex = tex.replace(
    'The model is trained on benign traffic\nrather than on labeled examples of every botnet family.',
    'The model is trained exclusively on benign traffic,\nwith no labelled botnet examples used at any point in the anomaly stage.'
)

# Research gap section - more natural
tex = tex.replace(
    'The reviewed work provides strong evidence that traffic features\nand machine learning can identify botnet activity.',
    'The works reviewed here collectively demonstrate that network-traffic\nfeatures combined with machine learning can identify botnet activity\nquite effectively.'
)

tex = tex.replace(
    'BotnetLens focuses on two questions within its CTU-13 setting.\nFirst, how does the detector respond to a botnet family excluded\nfrom training?',
    'Within its CTU-13 setting, BotnetLens focuses on two questions\nthat the literature leaves relatively underexplored.\nFirst: how does the detector respond to a botnet family it has\nnever seen during training?'
)

tex = tex.replace(
    'Second, how does detection change as malicious traffic becomes\nmore or less prevalent?',
    'Second: how does detection hold up as the proportion of malicious\ntraffic shifts across the full 0--100\\% range?'
)

print('All humanization fixes applied')
print('Final length:', len(tex))

with open(src, 'w', encoding='utf-8') as f:
    f.write(tex)

print('File written successfully.')
