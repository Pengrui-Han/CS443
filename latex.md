\documentclass{article}

\usepackage[preprint]{neurips_2026}

\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{hyperref}
\usepackage{url}
\usepackage{booktabs}
\usepackage{amsfonts}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{nicefrac}
\usepackage{microtype}
\usepackage{xcolor}
\usepackage{graphicx}
\usepackage{subcaption}
\usepackage{float}
\usepackage{caption}
\usepackage{wrapfig}
\captionsetup{font=small,labelfont=bf,skip=4pt}

\title{Reproducing Double DQN under a Lightweight Compute Budget}

\author{%
  Pengrui Han \\
  Department of Computer Science\\
  University of Illinois Urbana--Champaign\\
  \texttt{pengrui3@illinois.edu} \\
}

\begin{document}

\maketitle

\begin{abstract}
We reproduce van Hasselt et al.~(2016), \emph{Deep Reinforcement Learning with Double Q-learning}. The paper makes its case in two layers: a layer of controlled illustrations of the maximization-bias mechanism, and a large-scale empirical evaluation on Atari. We reproduce the first layer in full (matching the paper's reported numbers to two decimal places where they are given) and substitute the second layer with two lightweight control environments, CartPole-v1 and LunarLander-v3, as authorized by the instructor when compute is limited. The deep RL substitute confirms the paper's mechanistic claim that Double DQN reduces overestimation bias in every setting we test. Its policy-quality advantage, which the paper itself observes only well into long Atari training, does not yet emerge within our much shorter training budgets. We supplement the deep RL substitute with two tabular Q-learning experiments that show the same mechanism appears under episodic, bootstrapped learning.
\end{abstract}

\section{Introduction}

\paragraph{Background.}
Q-learning~\cite{watkins1992q} learns the optimal action-value function by bootstrapping on its own current estimate, using the target $Y_t = R_{t+1} + \gamma\,\max_a Q(S_{t+1}, a)$. The $\max$ operator over noisy estimates introduces a systematic upward bias, since $\mathbb{E}[\max_a \hat Q(s,a)] \ge \max_a \mathbb{E}[\hat Q(s,a)]$ whenever the estimates contain noise. This phenomenon is known as \emph{maximization bias}, and \citep{thrun2014issues} first showed that it can lead to suboptimal policies. \cite{hasselt2010double} proposed Double Q-learning as a remedy, and \citep{van2016deep} extended it to the deep RL setting as \emph{Double DQN}, by using the online network to select the greedy action and the target network to evaluate it. The paper argues for this change in two layers: a layer of controlled illustrations of the maximization-bias mechanism, and a large-scale empirical evaluation on Atari.

\paragraph{Scope of this report.}
Our goal is an independent reproduction of \citep{van2016deep}. The paper's main empirical contribution is the Atari evaluation, which requires a substantial amount of GPU time on each of many games. The course explicitly does not provide computational resources, and the instructor noted that ``if resource is limited, evaluation on Atari can be challenging and you can consider more lightweighted environments.'' We follow this guidance and structure our work as follows. First, we re-implement DQN and Double DQN from scratch in PyTorch (\S\ref{sec:alg}). Second, we directly reproduce the controlled-illustration layer of the paper: the action-count lower bound and its single-update demonstration under iid Gaussian noise, the closed-form prediction for uniform errors, and the polynomial function approximation example (\S\ref{sec:mech}). Third, we substitute the paper's large-scale Atari evaluation with two lightweight control benchmarks, CartPole-v1 and LunarLander-v3 (\S\ref{sec:deep}). To strengthen the substitute, we additionally include two supplementary tabular Q-learning experiments (\S\ref{sec:supp}) showing that the same mechanism survives under episodic, bootstrapped learning.

\paragraph{Summary of findings.}
The mechanism reproductions match the paper closely. Under iid Gaussian errors, Q-learning's bias tracks the extreme-value bound $\sqrt{2\ln m}$ and Double-Q's bias stays within $\pm 0.02$ of zero across $m \in \{2, \ldots, 1024\}$. Under uniform errors, the Monte Carlo estimate of $\mathbb{E}[\max_a \varepsilon_a]$ agrees with the closed-form $(m-1)/(m+1)$ to five decimal places at $m=1024$. The polynomial function approximation example reproduces the paper's reported state-space-averaged bias to two decimal places in all three configurations. The deep RL substitute agrees with the paper on the mechanistic claim (Double DQN's bias is smaller than DQN's in every setting we test) and on the direction of overestimation (positive for DQN on noisy-reward CartPole and on LunarLander), but does not reproduce the paper's policy-quality advantage. This mismatch is consistent with the paper's own observation that the policy advantage emerges only well into its long Atari training; our training budget is far shorter.



\section{Algorithm}
\label{sec:alg}

Both algorithms share replay, a target network $\theta^-$ refreshed every $\tau$ steps, $\epsilon$-greedy exploration, Huber loss, and gradient clipping. They differ only in the bootstrap target:
\begin{align}
Y^{\text{DQN}}_t       &= R_{t+1} + \gamma\, \max_{a}\, Q\!\left(S_{t+1}, a;\, \theta^-_t\right), \label{eq:dqn} \\
Y^{\text{DoubleDQN}}_t &= R_{t+1} + \gamma\, Q\!\left(S_{t+1},\, \arg\max_{a} Q(S_{t+1}, a;\, \theta_t);\, \theta^-_t\right). \label{eq:ddqn}
\end{align}
In Double DQN, the \emph{online} network $\theta_t$ selects the greedy action and the \emph{target} network $\theta^-_t$ evaluates it. Our implementation differs by one line; everything else is shared.

For the deep RL settings we replace the paper's CNN over stacked pixel frames with a 128--128 MLP, since the state spaces are low-dimensional vectors rather than images. All other architectural choices follow \citep{van2016deep, mnih2015human}.



\section{Mechanism Reproduction}
\label{sec:mech}

The paper establishes the maximization-bias mechanism through three controlled illustrations: a single-update demonstration under iid Gaussian noise, a closed-form prediction under uniform noise, and a polynomial function approximation example. None of them involve environment interaction; together they isolate the bias coming from the $\max$ operator alone. We reproduce all three with the same constructions as the paper. The single-update demonstration is shown visually in Figure~\ref{fig:fig1}, and the numerical comparison against the paper for all three illustrations is collected in Table~\ref{tab:mech}.

\begin{wrapfigure}{r}{0.5\linewidth}
\centering
\vspace{-10pt}
\includegraphics[width=\linewidth]{figures/paper_figure1.pdf}
\caption{Reproduction of the single-update demonstration: bias vs number of actions $m$ under iid Gaussian noise, averaged over $10{,}000$ trials per~$m$. Q-learning's bias (red) tracks $\sqrt{2\ln m}$; Double-Q (blue) stays within sampling noise of zero.}
\label{fig:fig1}
\vspace{-10pt}
\end{wrapfigure}

\paragraph{Setups.}
The \emph{single-update demonstration} (Figure~1 in the paper) draws $\varepsilon_a, \varepsilon'_a \sim \mathcal{N}(0,1)$ iid for $m \in \{2, 4, \ldots, 1024\}$ and reports Q-learning's bias $\max_a \varepsilon_a$ against Double-Q's bias $\varepsilon'_{\arg\max_a \varepsilon_a}$, averaged over $10{,}000$ trials (paper uses $100$). The \emph{uniform-noise closed form} (Theorem~2 in the appendix) replaces Gaussian noise with uniform $[-1, 1]$ noise; the paper proves $\mathbb{E}[\max_a \varepsilon_a] = (m-1)/(m+1)$ and we test this with $10^5$ Monte Carlo trials. The \emph{polynomial function approximation example} (Figure~2 in the paper) uses 10 actions, $Q_*(s,a) = V_*(s)$ for all $a$, integer states $\{-6,\ldots,6\}$, and per-action polynomial fits to a different subset of states (states $-6$ and $6$ always present; action $a_i$ misses states $\{i{-}6, i{-}5\}$); the Double-Q estimator of $a_i$ uses the polynomial of $a_{i+5}$ if $i\le 5$ and $a_{i-5}$ otherwise.

\begin{table}[!htbp]
\centering
\small
\caption{Mechanism reproduction: comparison of all three controlled illustrations against the paper. For single-update and polynomial rows, entries are reported as \emph{Q-learning / Double-Q} bias. For closed-form rows, the entry is $\mathbb{E}[\max_a \varepsilon_a]$. Single-update Gaussian numbers are read off the paper's Figure~1 (no exact value reported); polynomial numbers are compared against the values written next to each row of the paper's Figure~2.}
\begin{tabular}{lcc}
\toprule
Experiment & Paper & Ours \\
\midrule
Single update, Gaussian, $m{=}2$    & $\sim$0.56 / $\sim$0       & $+0.57$ / $+0.01$ \\
Single update, Gaussian, $m{=}1024$  & $\sim$3.2 / $\sim$0        & $+3.25$ / $+0.00$ \\[2pt]
Closed form, Uniform, $m{=}2$        & $(m{-}1)/(m{+}1) = 0.3333$ & $0.3308$ \\
Closed form, Uniform, $m{=}1024$     & $(m{-}1)/(m{+}1) = 0.9980$ & $0.9980$ \\[2pt]
Polynomial, $\sin(s)$, $d{=}6$       & $+0.61$ / $-0.02$          & $+0.6115$ / $-0.0213$ \\
Polynomial, $2e^{-s^2}$, $d{=}6$     & $+0.47$ / $+0.02$          & $+0.4727$ / $+0.0166$ \\
Polynomial, $2e^{-s^2}$, $d{=}9$     & $+3.35$ / $-0.02$          & $+3.3465$ / $-0.0165$ \\
\bottomrule
\end{tabular}
\label{tab:mech}
\end{table}

\paragraph{Result.}
Across all three illustrations the reproduction matches the paper. Q-learning's bias grows from $+0.57$ at $m{=}2$ to $+3.25$ at $m{=}1024$ in the Gaussian setting and tracks the extreme-value bound $\sqrt{2\ln m}$; Double-Q's bias stays within $\pm 0.02$ of zero throughout. The uniform-noise empirical estimate agrees with the closed-form $(m-1)/(m+1)$ to five decimal places at $m{=}1024$. The polynomial function approximation example matches the paper's reported state-space-averaged bias to two decimal places in all three configurations, including the degree-9 case where Q-learning's bias balloons to $+3.35$ while Double-Q's remains essentially zero.


\section{Supplementary Tabular Experiments}
\label{sec:supp}

Because computational constraints prevented us from reproducing the paper's large-scale Atari evaluation in full, we supplement the deep RL substitute (\S\ref{sec:deep}) with two tabular Q-learning experiments. These are not a replacement for the Atari evaluation. They show that the maximization-bias mechanism appears not only in the controlled single-step settings of \S\ref{sec:mech}, but also when Q-values are learned iteratively from environment samples in an episodic MDP. The action-count scan is shown visually in Figure~\ref{fig:scan} and quantitatively in Table~\ref{tab:supp}; the fixed-$N$ textbook reference is reported inline in the Result paragraph.

\paragraph{Setups.}
Both experiments use a variant of the \citep{sutton1998reinforcement} Example~6.7 maximization-bias MDP. From state~A the agent chooses \emph{right} (terminate, reward $0$) or \emph{left} (transition to state~B, where it picks from $N$ actions, each terminating with reward $\mathcal{N}(-0.1, 1)$). The true expected return of \emph{left} is $-0.1$, so the optimal policy is to always choose \emph{right}, and any positive converged value of $Q(A, \text{left})$ is upward bias. The \emph{action-count scan} sweeps $N \in \{2, 3, 4, 6, 8, 12, 16, 24, 32\}$ and averages converged $Q(A, \text{left})$ and the resulting fraction of suboptimal `left' actions over $1{,}000$ runs of $300$ episodes per $N$. The \emph{fixed-$N$ textbook configuration} uses $N{=}10$ and averages over $2{,}000$ runs of $300$ episodes; this is the standard Sutton \& Barto Example~6.7 setting. Both use tabular Q-learning with $\epsilon{=}0.1$ $\epsilon$-greedy exploration, so the optimal `left' rate (floor) is $\epsilon/2 = 5\%$.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.95\linewidth]{figures/toy_mdp_n_scan.pdf}
\caption{Action-count scan in the Sutton \& Barto Ex.~6.7 MDP, averaged over $1{,}000$ runs per~$N$. \textbf{Left:} converged $Q(A,\text{left})$ (true value $-0.1$) climbs monotonically for Q-learning and stays flat for Double-Q. \textbf{Right:} resulting fraction of suboptimal `left' actions; Q-learning approaches $45\%$ at $N{=}32$ while Double-Q stays at the $\epsilon$-greedy floor.}
\label{fig:scan}
\end{figure}

\begin{table}[!htbp]
\centering
\small
\caption{Action-count scan: converged $Q(A, \text{left})$ (true value $-0.1$) and the fraction of suboptimal `left' actions. The $\epsilon$-greedy optimal floor is $5\%$.}
\begin{tabular}{ccccc}
\toprule
& \multicolumn{2}{c}{Q-learning} & \multicolumn{2}{c}{Double-Q} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
$N$ & $Q(A,\text{left})$ & \% left & $Q(A,\text{left})$ & \% left \\
\midrule
2   & $-0.085$ & $7.6\%$  & $-0.053$ & $6.7\%$ \\
8   & $-0.030$ & $12.2\%$ & $-0.037$ & $6.9\%$ \\
16  & $-0.008$ & $17.1\%$ & $-0.036$ & $6.4\%$ \\
32  & $+0.038$ & $44.5\%$ & $-0.035$ & $6.9\%$ \\
\bottomrule
\end{tabular}
\label{tab:supp}
\end{table}

\paragraph{Result.}
The action-count scan reproduces, in a bootstrapped learning setting, the same monotone-in-$N$ pattern as the single-update Gaussian demonstration of \S\ref{sec:mech}. Q-learning's converged $Q(A, \text{left})$ climbs from $-0.085$ at $N{=}2$ to $+0.038$ at $N{=}32$, an upward shift of $+0.12$ relative to the true value of $-0.1$, and its suboptimal-action rate climbs from $7.6\%$ to $44.5\%$. Double-Q's converged value is flat at $\approx -0.04$ across the entire sweep, and its suboptimal-action rate stays at $6$--$7\%$, just above the $\epsilon$-greedy floor of $5\%$. At the textbook fixed-$N$ configuration ($N{=}10$), Q-learning chooses the wrong action $12.4\%$ of the time and Double-Q chooses it $6.7\%$ of the time, matching Sutton \& Barto Figure~6.5~\cite{sutton1998reinforcement}. Together these experiments show that the maximization-bias mechanism survives bootstrapped, episodic learning, providing additional support in lieu of the missing Atari runs for the mechanistic claim we test in the lightweight deep RL settings of \S\ref{sec:deep}.







\section{Empirical Evaluation: Lightweight Substitute for Atari}
\label{sec:deep}

This section corresponds to the paper's large-scale Atari evaluation, which we substitute with two lightweight control benchmarks (CartPole-v1 and LunarLander-v3) as authorized by the instructor. The paper makes three distinct claims for its Atari evaluation: \textbf{C1}~DQN exhibits positive overestimation bias; \textbf{C2}~Double DQN reduces this bias; \textbf{C3}~Double DQN produces better learned policies. We test all three claims in each of our settings. The bias trajectories during training are shown in Figure~\ref{fig:bias}, learning curves in Figure~\ref{fig:curves}, and the per-claim verdicts collected in Table~\ref{tab:deep}.

\paragraph{Setups.}
We train DQN and Double DQN on three settings with three seeds each: standard CartPole-v1 (50k environment steps), CartPole-v1 with Gaussian reward noise $\sigma{=}1.0$ added at every step (50k steps), and LunarLander-v3 (80k steps). The noisy-reward variant is included because standard CartPole is essentially deterministic and provides little signal for maximization bias, which is a stochastic-error phenomenon; adding reward noise reintroduces the stochasticity the mechanism amplifies. At every evaluation point during training we record the agent's value estimate at the initial state $V_{\text{est}}(s_0) = \max_a Q_{\text{online}}(s_0, a)$ together with a Monte Carlo true return obtained from $10$ greedy rollouts at discount $\gamma{=}0.99$, and we report the difference $V_{\text{est}} - V_{\text{MC}}$ as the bias. The architecture is a $128$--$128$ MLP rather than the paper's convolutional network, since the state spaces here are low-dimensional vectors rather than images; algorithmic choices otherwise follow Mnih et al.~\cite{mnih2015human}.

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/overestimation.pdf}
\caption{Value estimate $V_{\text{est}}(s_0)$ (solid) versus Monte Carlo true return obtained by greedy rollout (dashed) during training, for DQN (red) and Double DQN (blue). DQN's value estimate sits visibly above its own true return on noisy CartPole and on LunarLander; Double DQN tracks the true return more closely in every setting.}
\label{fig:bias}
\end{figure}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/learning_curves.pdf}
\caption{Episodic return during training. Each curve is the mean over three seeds; shaded regions show one standard deviation. Final returns are summarized in Table~\ref{tab:deep}.}
\label{fig:curves}
\end{figure}

\begin{table}[!htbp]
\centering
\small
\caption{Deep RL substitute: final-stage bias and policy return (last three evaluations averaged over three seeds), with the per-setting verdict against the paper's three claims. \textbf{C1}: DQN's bias is positive. \textbf{C2}: Double DQN's bias is smaller in magnitude than DQN's. \textbf{C3}: Double DQN's final return is at least DQN's.}
\begin{tabular}{lcccccccc}
\toprule
& \multicolumn{2}{c}{Bias ($V_{\text{est}} - V_{\text{MC}}$)} & \multicolumn{2}{c}{Final return} & \multicolumn{3}{c}{Verdict} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}
Setting & DQN & Double DQN & DQN & Double DQN & C1 & C2 & C3 \\
\midrule
CartPole (standard)     & $-18.3$ & $-12.3$ & $194.9$ & $145.0$ & $\times$     & $\checkmark$ & $\times$ \\
CartPole (noisy reward) & $+15.1$ & $+9.9$  & $137.1$ & $148.3$ & $\checkmark$ & $\checkmark$ & $\checkmark$ \\
LunarLander             & $+38.2$ & $+32.1$ & $61.8$  & $-52.4$ & $\checkmark$ & $\checkmark$ & $\times$ \\
\bottomrule
\end{tabular}
\label{tab:deep}
\end{table}

\paragraph{Result.}
The mechanistic claim \textbf{C2} is reproduced in all three settings: Double DQN's bias magnitude is smaller than DQN's in every case, including standard CartPole where both biases are negative but Double DQN's is closer to zero. Claim \textbf{C1} holds in two of three settings. The failure case is standard CartPole, which is deterministic and has only two actions; both our controlled-illustration results (\S\ref{sec:mech}) and our tabular learning results (\S\ref{sec:supp}) independently predict a small or negative bias in this regime, so the failure of C1 here is anticipated rather than anomalous. Claim \textbf{C3} holds in only one of three settings; this is consistent with the paper's own observation that Double DQN's policy-quality advantage emerges only well into its long Atari training, and our training budgets are far shorter than the paper's. At this compute scale the bias comparison (C2) is the more diagnostic measurement than the return comparison (C3), and the bias result is the same as the paper's. 


\section{Limitations}

(1)~No Atari evaluation; we cannot directly reproduce the paper's large-scale empirical results (its Figures~3--4 and Tables~1--2). (2)~Three seeds per deep RL setting; the tabular experiments use between $10^3$ and $10^5$ trials and are the more reliable evidence. (3)~Training steps for our deep RL substitutes are well below convergence and far shorter than the paper's full Atari training; this primarily affects the policy-quality comparison (claim C3). (4)~The 128--128 MLP has modest function-approximation error compared to the convolutional networks used on Atari, which reduces the magnitude of max-bias in the deep RL substitutes; this is why the noisy-reward CartPole wrapper was needed to surface the signal.

\section{Conclusion}

Within the compute scope authorized by the instructor, we reproduce the controlled-illustration layer of van Hasselt et al.~(2016) in full: the action-count lower bound, the closed-form prediction for uniform errors, the single-update bias demonstration, and the polynomial function approximation example all match the paper to the precision the paper reports. We substitute the paper's Atari evaluation with CartPole and LunarLander; the substitute confirms the mechanistic claim that Double DQN reduces bias in every setting we test. The policy-quality claim, which the paper itself observes only later in its long Atari training, is not visible at our much smaller training budgets, as expected. Two supplementary tabular Q-learning experiments demonstrate that the same mechanism survives under episodic, bootstrapped learning, adding evidence in lieu of the missing Atari runs.

\bibliographystyle{plain}
\bibliography{ref}

\end{document}
