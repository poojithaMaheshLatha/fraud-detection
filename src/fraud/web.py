"""The public website served at `/`: a live ledger, live scoring, results from the latest run, method, API."""

SITE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fraud Decisioning · cost-aware fraud detection</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&family=Libre+Franklin:wght@400;500;600;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
/* VOICE: a classic financial-report case study: authoritative, calm, exact
   IDEA: the risk desk's ledger: transactions stream in, each is weighed in dollars, the costly ones are stopped
   PICTURE: a live ledger in the hero scored by the real model; charts drawn from the latest run
   COLOUR/TYPE: security-desk midnight navy; cyan for trust and actions, green for safe/money kept, red for fraud, amber for warning; Source Serif headlines, Libre Franklin text
   LAYOUT: wide landscape grids; ink ticker band; results laid out like a report front page */
:root{--paper:#0a1020;--paper2:#0e1628;--card:#111b30;--rule:#22304d;--ink:#eaf0fa;--ink2:#c2cce0;--mute:#8b97b2;
--teal:#2fd39a;--teal-soft:rgba(47,211,154,.14);--claret:#ff4d6d;--claret-soft:rgba(255,77,109,.15);--gold:#f5b942;
--cyan:#3ab7f0;--track:#1c2742;--deep:#060b16;color-scheme:dark}
*{box-sizing:border-box;min-width:0}html{scroll-behavior:smooth;scroll-padding-top:76px}
body{margin:0;background:var(--paper);color:var(--ink);font:16.5px/1.6 "Libre Franklin",system-ui,sans-serif;-webkit-font-smoothing:antialiased;overflow-x:clip}
h1,h2,h3{font-family:"Source Serif 4",Georgia,serif;font-weight:700;letter-spacing:-0.01em;margin:0;color:var(--ink)}
a{color:var(--teal)}
.wrap{max-width:1440px;margin:0 auto;padding:0 max(3.5vw,20px)}
.num{font-variant-numeric:tabular-nums}
/* nav */
nav{position:sticky;top:0;z-index:30;background:rgba(10,16,32,.82);backdrop-filter:blur(10px);border-bottom:1px solid var(--rule)}
nav .wrap{display:flex;align-items:center;justify-content:space-between;height:68px;gap:16px}
.brand{display:flex;align-items:center;gap:12px;text-decoration:none;color:var(--ink)}
.brand b{font:700 21px "Source Serif 4",Georgia,serif}.brand small{display:block;font:500 12px "Libre Franklin";color:var(--mute);margin-top:-2px}
.seal{width:36px;height:36px;border-radius:50%;border:2px solid var(--cyan);box-shadow:0 0 14px rgba(58,183,240,.4);display:grid;place-items:center}
.links{display:flex;gap:2px;align-items:center}.links a{color:var(--ink2);text-decoration:none;font-weight:500;font-size:15px;padding:8px 13px;border-radius:6px}
.links a:hover{background:rgba(255,255,255,.06)}.links a.cta{background:var(--cyan);color:#04121c;margin-left:8px;font-weight:600}
@media(max-width:860px){.links a:not(.cta){display:none}}
/* hero */
.hero{padding:56px 0 64px;border-bottom:1px solid var(--rule);position:relative;overflow:hidden}
.hero::before{content:"";position:absolute;inset:0;background:radial-gradient(760px 420px at 78% 30%,rgba(58,183,240,.18),transparent 70%),radial-gradient(520px 320px at 8% 95%,rgba(255,77,109,.10),transparent 70%),linear-gradient(rgba(255,255,255,.035) 1px,transparent 1px) 0 0/44px 44px,linear-gradient(90deg,rgba(255,255,255,.035) 1px,transparent 1px) 0 0/44px 44px;-webkit-mask-image:radial-gradient(ellipse at 60% 40%,#000 40%,transparent 85%);mask-image:radial-gradient(ellipse at 60% 40%,#000 40%,transparent 85%);pointer-events:none}
.hero .wrap{display:grid;grid-template-columns:minmax(0,.92fr) minmax(0,1.08fr);gap:56px;align-items:center;position:relative}
@media(max-width:1050px){.hero .wrap{grid-template-columns:minmax(0,1fr)}}
.kicker{font:600 14px "Libre Franklin";color:var(--cyan);margin-bottom:14px;display:flex;align-items:center;gap:10px}
.kicker::before{content:"";width:28px;height:2px;background:var(--cyan)}
.hero h1{font-size:clamp(40px,5.2vw,68px);line-height:1.02;text-wrap:balance}
.standfirst{font-size:19.5px;color:var(--ink2);max-width:46ch;margin:20px 0 28px;line-height:1.55}
.btns{display:flex;gap:12px;flex-wrap:wrap}
.btn{display:inline-flex;align-items:center;gap:10px;min-height:50px;padding:0 24px;border-radius:6px;font:600 16px "Libre Franklin";text-decoration:none;border:0;cursor:pointer;transition:transform .15s,box-shadow .15s}
.btn:hover{transform:translateY(-1px);box-shadow:0 10px 28px rgba(58,183,240,.30)}
.btn.primary{background:var(--cyan);color:#04121c}.btn.ghost{background:transparent;color:var(--ink);border:1.5px solid var(--ink)}
.btn:focus-visible,button:focus-visible,input:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid var(--cyan);outline-offset:2px}
.hstats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0;margin-top:40px;border-top:1px solid var(--rule)}
.hstats div{padding:16px 16px 0 0}.hstats div+div{padding-left:16px;border-left:1px solid var(--rule)}
.hstats b{display:block;font:700 34px "Source Serif 4",Georgia,serif;font-variant-numeric:tabular-nums}
.hstats span{color:var(--mute);font-size:14px}
/* ledger */
.ledger{background:var(--deep);color:#dbe4f3;border-radius:14px;padding:22px 24px 18px;box-shadow:0 40px 90px -30px rgba(58,183,240,.35),0 0 0 1px rgba(58,183,240,.28);position:relative;overflow:hidden}
.ledger::after{content:"";position:absolute;left:0;right:0;top:0;height:2px;background:linear-gradient(90deg,transparent,var(--cyan),transparent);animation:scan 3.2s linear infinite;opacity:.8}
@keyframes scan{from{transform:translateX(-100%)}to{transform:translateX(100%)}}
.lhead{display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:14px}
.lhead b{font:700 19px "Source Serif 4",Georgia,serif;color:#fff}.live{font:600 12.5px "Libre Franklin";color:#7fd1d8;display:flex;align-items:center;gap:7px}
.live i{width:8px;height:8px;border-radius:50%;background:#3fd0a0;box-shadow:0 0 0 0 rgba(63,208,160,.7);animation:pulse 1.6s infinite}
@keyframes pulse{70%{box-shadow:0 0 0 9px rgba(63,208,160,0)}100%{box-shadow:0 0 0 0 rgba(63,208,160,0)}}
.lcols,.lrow{display:grid;grid-template-columns:62px minmax(0,1.1fr) 84px minmax(0,1fr) 88px;gap:12px;align-items:center}
.lcols{font:600 11.5px "Libre Franklin";color:#9e938a;padding:0 0 8px;border-bottom:1px solid #3a3532}
.lrows{height:336px;overflow:hidden;position:relative}
.lrow{height:48px;border-bottom:1px solid #2c2826;font-size:14px;animation:slidein .55s cubic-bezier(.2,.8,.2,1)}
@keyframes slidein{from{opacity:0;transform:translateY(-14px)}to{opacity:1;transform:none}}
.lrow .t{font:13px "JetBrains Mono",monospace;color:#9e938a}.lrow .a{text-align:right;font-variant-numeric:tabular-nums;color:#fff}
.rbar{height:6px;border-radius:3px;background:#2f2a28;overflow:hidden}.rbar i{display:block;height:100%;border-radius:3px;width:0;transition:width .9s cubic-bezier(.2,.8,.2,1)}
.tag{justify-self:end;font:600 12px "Libre Franklin";padding:4px 9px;border-radius:4px}
.tag.ok{background:rgba(63,208,160,.14);color:#6fe0b6}.tag.rv{background:rgba(229,72,107,.18);color:#ff8fa8;box-shadow:0 0 18px rgba(229,72,107,.35)}
.lfoot{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:14px;padding-top:14px;border-top:1px solid #3a3532}
.lfoot b{display:block;font:700 22px "Source Serif 4",Georgia,serif;color:#fff;font-variant-numeric:tabular-nums}.lfoot span{font-size:12.5px;color:#9e938a}
.lnote{font-size:12px;color:#8a8079;margin-top:10px}
@media(max-width:560px){.lcols,.lrow{grid-template-columns:52px minmax(0,1fr) 70px 74px}.lcols .hide,.lrow .rbar{display:none}}
/* ticker band */
.band-ink{background:var(--deep);color:#dbe4f3;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule)}
.ticker{display:grid;grid-template-columns:repeat(4,minmax(0,1fr))}
.ticker div{padding:28px 24px;border-left:1px solid var(--rule)}.ticker div:first-child{border-left:0;padding-left:0}
.ticker b{display:block;font:700 clamp(30px,3.4vw,46px) "Source Serif 4",Georgia,serif;color:#fff;line-height:1.05;font-variant-numeric:tabular-nums}
.ticker b.teal{color:var(--teal);text-shadow:0 0 24px rgba(47,211,154,.35)}.ticker span{color:var(--mute);font-size:14.5px}
@media(max-width:900px){.ticker{grid-template-columns:repeat(2,minmax(0,1fr))}.ticker div:nth-child(3){border-left:0;padding-left:0}}
/* sections */
section.s{padding:84px 0}
.shead{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:40px;align-items:end;margin-bottom:34px;padding-bottom:22px;border-bottom:1px solid var(--rule)}
@media(max-width:900px){.shead{grid-template-columns:minmax(0,1fr);gap:10px}}
.shead h2{font-size:clamp(32px,3.6vw,46px);line-height:1.05}.shead p{margin:0;color:var(--ink2);font-size:17.5px}
.card{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:24px}
.card h3{font-size:21px;margin-bottom:4px}.sub{color:var(--mute);font-size:14.5px;margin:0 0 14px}
/* scoring */
.score{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(0,.9fr) minmax(0,1fr);gap:18px;align-items:stretch}
@media(max-width:1150px){.score{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.score .why{grid-column:1/-1}}
@media(max-width:760px){.score{grid-template-columns:minmax(0,1fr)}}
.presets{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:4px}
.presets button{font:600 14px "Libre Franklin";padding:9px 14px;border-radius:999px;border:1.5px solid var(--rule);background:var(--card);color:var(--ink);cursor:pointer;min-height:40px}
.presets button[aria-pressed=true]{background:var(--cyan);color:#04121c;border-color:var(--cyan)}
.g2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
label{display:block;font-size:13px;color:var(--mute);margin:12px 0 5px;font-weight:500}
input,select{width:100%;font:16px "Libre Franklin";padding:10px 12px;border:1.5px solid var(--rule);border-radius:7px;background:#0b1426;color:var(--ink);min-height:46px}
.go{width:100%;margin-top:18px}
.verdict-card{display:flex;flex-direction:column;align-items:center;text-align:center;justify-content:center;gap:6px}
.verdict-card svg{width:100%;max-width:300px}
.pill{display:inline-block;font:700 14px "Libre Franklin";padding:6px 14px;border-radius:999px}
.pill.review{background:var(--claret-soft);color:var(--claret)}.pill.approve{background:var(--teal-soft);color:var(--teal)}
.big{font:700 44px "Source Serif 4",Georgia,serif;line-height:1;font-variant-numeric:tabular-nums}
.money{width:100%;display:grid;gap:10px;margin-top:14px;text-align:left}
.money .row{display:grid;grid-template-columns:minmax(0,1fr) 78px;gap:4px 10px;font-size:14px}
.money .bar{grid-column:1/-1;height:10px;border-radius:5px;background:var(--track);overflow:hidden}.money .bar i{display:block;height:100%;border-radius:5px;width:0;transition:width .8s cubic-bezier(.2,.8,.2,1)}
.money .v{text-align:right;font-weight:600;font-variant-numeric:tabular-nums}
.reasons{list-style:none;margin:0;padding:0;display:grid;gap:12px}
.reasons li{display:grid;grid-template-columns:minmax(0,1fr) 120px;gap:12px;align-items:center;font-size:14.5px;padding-bottom:10px;border-bottom:1px solid var(--rule)}
.reasons small{display:block;color:var(--mute);font-size:12.5px}
.div{height:10px;position:relative;background:linear-gradient(90deg,transparent 49.5%,var(--rule) 49.5%,var(--rule) 50.5%,transparent 50.5%)}
.div i{position:absolute;top:1px;bottom:1px;border-radius:4px;width:0;transition:width .8s cubic-bezier(.2,.8,.2,1)}
.empty{color:var(--mute);display:grid;place-items:center;min-height:300px;text-align:center}
/* report grid */
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);margin-bottom:26px}
.kpis div{padding:18px 20px}.kpis div+div{border-left:1px solid var(--rule)}
.kpis span{color:var(--mute);font-size:14px}.kpis b{display:block;font:700 34px "Source Serif 4",Georgia,serif;font-variant-numeric:tabular-nums}
.kpis b.teal{color:var(--teal)}
@media(max-width:900px){.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.kpis div:nth-child(3){border-left:0}}
.report{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:18px}
.c7{grid-column:span 7}.c5{grid-column:span 5}.c6{grid-column:span 6}.c4{grid-column:span 4}.c8{grid-column:span 8}.c12{grid-column:span 12}
@media(max-width:1000px){.report>*{grid-column:1/-1}}
.hbars{display:grid;gap:11px}
.hbars .row{display:grid;grid-template-columns:minmax(0,200px) minmax(0,1fr) 72px;gap:12px;align-items:center;font-size:14px}
.hbars .lab{line-height:1.25}.hbars .bar{height:16px;background:var(--track);border-radius:3px;overflow:hidden}
.hbars .bar i{display:block;height:100%;width:0;background:#5b6b8c;border-radius:3px;transition:width 1.1s cubic-bezier(.2,.8,.2,1)}
.hbars .v{text-align:right;font-weight:600;font-variant-numeric:tabular-nums;white-space:nowrap}
.hbars .row.hi .lab{font-weight:700}.hbars .row.hi .bar i{background:var(--teal);box-shadow:0 0 14px rgba(47,211,154,.45)}.hbars .row.bad .bar i{background:var(--claret)}
.fig{position:relative;height:300px}.fig svg{position:absolute;inset:0;width:100%;height:100%}
.tip{position:absolute;pointer-events:none;background:#1c2742;color:#fff;border:1px solid rgba(58,183,240,.5);font-size:12.5px;padding:6px 9px;border-radius:5px;white-space:nowrap;opacity:0;transition:opacity .12s;z-index:5}
.segs{display:grid;gap:16px}.segs h4{margin:0 0 6px;font:600 13px "Libre Franklin";color:var(--mute)}
.dots{position:relative;height:30px;border-bottom:1px solid var(--rule)}
.dots span{position:absolute;top:5px;width:18px;height:18px;margin-left:-9px;border-radius:50%;border:2px solid var(--card);box-shadow:0 0 10px rgba(58,183,240,.25);cursor:default}
.axis{display:flex;justify-content:space-between;font-size:12px;color:var(--mute);margin-top:4px}
.filmstrip{display:grid;grid-template-columns:240px minmax(0,1fr);gap:20px}
@media(max-width:800px){.filmstrip{grid-template-columns:minmax(0,1fr)}}
.thumbs{display:grid;gap:6px;align-content:start}
.thumbs button{text-align:left;font:600 14.5px "Libre Franklin";padding:11px 14px;border-radius:7px;border:1px solid var(--rule);background:var(--card);color:var(--ink2);cursor:pointer;min-height:44px}
.thumbs button[aria-selected=true]{background:var(--cyan);color:#04121c;border-color:var(--cyan)}
.shot{display:grid;justify-items:center}.shot img{width:100%;max-width:860px;max-height:460px;object-fit:contain;border-radius:8px;border:1px solid var(--rule);background:#fff;display:block}
.shot p{color:var(--mute);margin:10px 0 0}
/* method timeline */
.timeline{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:22px;position:relative}
.timeline::before{content:"";position:absolute;left:0;right:0;top:23px;height:2px;background:linear-gradient(90deg,var(--cyan),rgba(58,183,240,.15))}
.tstep{position:relative;padding-top:64px}
.tstep .n{position:absolute;top:0;left:0;width:48px;height:48px;border-radius:50%;background:var(--paper2);border:2px solid var(--cyan);color:var(--cyan);box-shadow:0 0 18px rgba(58,183,240,.35);display:grid;place-items:center;font:700 19px "Source Serif 4",Georgia,serif}
.tstep h3{font-size:21px;margin-bottom:8px}.tstep p{margin:0;color:var(--ink2)}
@media(max-width:900px){.timeline{grid-template-columns:minmax(0,1fr)}.timeline::before{left:23px;right:auto;top:0;bottom:0;width:2px;height:auto}.tstep{padding:0 0 0 70px}}
/* api */
.api{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr);gap:30px;align-items:start}
@media(max-width:900px){.api{grid-template-columns:minmax(0,1fr)}}
pre{margin:0;background:var(--deep);color:#d6e2f5;border:1px solid var(--rule);border-radius:10px;padding:22px;overflow-x:auto;font:13.5px/1.65 "JetBrains Mono",monospace}
.code{position:relative}.code button{position:absolute;top:12px;right:12px;font:600 13px "Libre Franklin";padding:7px 12px;border-radius:5px;border:0;background:rgba(255,255,255,.14);color:#fff;cursor:pointer}
.eps{list-style:none;padding:0;margin:18px 0 22px;display:grid;gap:0;border-top:1px solid var(--rule)}
.eps li{display:grid;grid-template-columns:170px minmax(0,1fr);gap:12px;padding:11px 0;border-bottom:1px solid var(--rule)}
.eps code{font:500 13.5px "JetBrains Mono",monospace;color:var(--cyan)}
footer{border-top:1px solid var(--rule);padding:30px 0 40px;font-size:14.5px;color:var(--ink2)}
footer .wrap{display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap}
.note{font-size:13px;color:var(--mute)}
/* reveal-on-scroll */
.reveal{opacity:0;transform:translateY(18px);transition:opacity .8s ease,transform .8s cubic-bezier(.2,.8,.2,1)}
.reveal.in{opacity:1;transform:none}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}.reveal{opacity:1;transform:none}}
</style>
</head>
<body>
<nav><div class="wrap">
  <a class="brand" href="#top"><span class="seal"><svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><path d="M9 1.5 15.5 4v5c0 4-2.8 6.6-6.5 7.5C5.3 15.6 2.5 13 2.5 9V4z" fill="none" stroke="#eaf0fa" stroke-width="1.6"/><path d="m6 9 2 2 4-4" fill="none" stroke="#3ab7f0" stroke-width="1.8" stroke-linecap="round"/></svg></span>
  <span><b>Fraud Decisioning</b><small>Cost-aware risk scoring</small></span></a>
  <div class="links"><a href="#score">Live scoring</a><a href="#results">Results</a><a href="#method">Method</a><a href="#api">API</a><a class="cta" href="/docs">API docs</a></div>
</div></nav>

<header class="hero" id="top"><div class="wrap">
  <div>
    <div class="kicker">Risk &amp; decisioning · case study</div>
    <h1>Stop the fraud that costs the most.</h1>
    <p class="standfirst">Most fraud models ask “how risky is this?” This one asks “what will it cost?” A transaction goes to
    review only when the expected loss of approving it outweighs the price of checking it.</p>
    <div class="btns"><a class="btn primary" href="#score">Score a transaction</a><a class="btn ghost" href="#results">Read the results</a></div>
    <div class="hstats">
      <div><b data-count="savings" data-fmt="pct0">–</b><span>of fraud losses avoided</span></div>
      <div><b data-count="pr_auc" data-fmt="dec2">–</b><span>PR-AUC, most recent period</span></div>
      <div><b data-count="recall" data-fmt="pct0">–</b><span>of fraud caught</span></div>
    </div>
  </div>
  <div class="ledger" aria-label="Live transaction ledger scored by the model">
    <div class="lhead"><b>Live ledger</b><span class="live"><i></i>Scored by the deployed model</span></div>
    <div class="lcols"><span>Time</span><span>Purchase</span><span style="text-align:right">Amount</span><span class="hide">Fraud risk</span><span style="text-align:right">Decision</span></div>
    <div class="lrows" id="lrows"></div>
    <div class="lfoot"><div><b id="l-n">0</b><span>transactions scored</span></div><div><b id="l-r">0</b><span>sent to review</span></div><div><b id="l-s">$0</b><span>expected loss stopped</span></div></div>
    <div class="lnote">Simulated transactions, real model decisions.</div>
  </div>
</div></header>

<div class="band-ink"><div class="wrap"><div class="ticker">
  <div><b class="teal" data-count="saved" data-fmt="money">–</b><span>saved on the test period vs. no model</span></div>
  <div><b data-count="cost_none" data-fmt="money">–</b><span>fraud loss with no model</span></div>
  <div><b data-count="cost_model" data-fmt="money">–</b><span>total cost with the model, reviews included</span></div>
  <div><b data-count="reviews" data-fmt="int">–</b><span>transactions sent to review</span></div>
</div></div></div>

<section class="s" id="score"><div class="wrap">
  <div class="shead reveal"><h2>Score a transaction</h2><p>Pick an example or enter your own. You get a calibrated probability of fraud, a
  decision in dollars, and the signals behind it.</p></div>
  <div class="score reveal">
    <form class="card" id="f">
      <div class="presets" role="group" aria-label="Examples">
        <button type="button" data-p="normal" aria-pressed="true">Everyday purchase</button>
        <button type="button" data-p="burst" aria-pressed="false">Suspicious burst</button>
        <button type="button" data-p="newcard" aria-pressed="false">Big ticket, new card</button>
      </div>
      <div class="g2">
        <div><label for="amt">Amount (USD)</label><input id="amt" name="TransactionAmt" type="number" step="0.01" min="0.01" required></div>
        <div><label for="prod">Product</label><select id="prod" name="ProductCD"><option value="W">W · goods</option><option value="C">C · digital</option><option value="H">H · services</option><option value="R">R · other</option><option value="S">S · other</option></select></div>
        <div><label for="c6">Card type</label><select id="c6" name="card6"><option>debit</option><option>credit</option></select></div>
        <div><label for="c4">Network</label><select id="c4" name="card4"><option>visa</option><option>mastercard</option><option>american express</option><option>discover</option></select></div>
        <div><label for="em">Email domain</label><input id="em" name="P_emaildomain" autocomplete="off"></div>
        <div><label for="dev">Device</label><select id="dev" name="DeviceType"><option value="">Unknown</option><option>desktop</option><option>mobile</option></select></div>
        <div><label for="d1">Days since card first seen</label><input id="d1" name="D1" type="number" min="0"></div>
        <div><label for="n24">Card uses, last 24 h</label><input id="n24" name="card1_n_24h" type="number" min="0"></div>
        <div><label for="gap">Minutes since last use</label><input id="gap" name="minutes_since_prev" type="number" min="0"></div>
        <div><label for="c1">Card ID</label><input id="c1" name="card1" type="number" min="1"></div>
      </div>
      <button class="btn primary go" type="submit">Score transaction</button>
    </form>
    <div class="card verdict-card" id="verdict" aria-live="polite"><div class="empty">Scoring…</div></div>
    <div class="card why"><h3>Why the model decided</h3><p class="sub">Each signal's push toward fraud (right) or away from it (left).</p><ul class="reasons" id="reasons"></ul></div>
  </div>
</div></section>

<section class="s" id="results" style="padding-top:20px"><div class="wrap">
  <div class="shead reveal"><h2>Results</h2><p id="r-intro">Measured on the most recent period: transactions the model never saw while
  learning or while its decision rule was chosen.</p></div>
  <div class="kpis reveal">
    <div><span>Cost with no model</span><b data-count="cost_none" data-fmt="money">–</b></div>
    <div><span>Cost with this model</span><b data-count="cost_model" data-fmt="money">–</b></div>
    <div><span>Saved</span><b class="teal" data-count="saved" data-fmt="money">–</b></div>
    <div><span>Alerts that are fraud</span><b data-count="precision" data-fmt="pct0">–</b></div>
  </div>
  <div class="report">
    <div class="card c7 reveal"><h3>What each decision rule would have cost</h3><p class="sub">Lost fraud, chargebacks and review fees on the test period. Lower is better.</p><div class="hbars" id="c-pol"></div></div>
    <div class="card c5 reveal"><h3>Which model ranks fraud best</h3><p class="sub">PR-AUC on the test period. Accuracy is meaningless at this fraud rate: approving everything is ~96% accurate.</p><div class="hbars" id="c-mod"></div></div>
    <div class="card c8 reveal" id="curve-card"><h3>Every threshold, priced</h3><p class="sub">Total cost on the validation period at each cut-off on fraud probability (log scale). Hover to read.</p><div class="fig" id="c-curve"></div></div>
    <div class="card c4 reveal"><h3>Model health over time</h3><p class="sub">PR-AUC across recent slices of the test period.</p><div class="fig" id="c-drift" style="height:200px"></div><p class="note" id="drift-note"></p></div>
    <div class="card c6 reveal"><h3>The signals it relies on</h3><p class="sub">Most important features, in plain language.</p><div class="hbars" id="c-imp"></div></div>
    <div class="card c6 reveal"><h3>Where fraud slips through</h3><p class="sub">Share of fraud caught in each group (dot = one group; hover for detail).</p><div class="segs" id="c-seg"></div></div>
    <div class="card c12 reveal"><h3 style="margin-bottom:14px">Report figures</h3><div class="filmstrip"><div class="thumbs" role="tablist" id="g-tabs"></div><div class="shot" id="g-shot"></div></div></div>
  </div>
</div></section>

<section class="s" id="method" style="background:var(--paper2);border-top:1px solid var(--rule);border-bottom:1px solid var(--rule)"><div class="wrap">
  <div class="shead reveal"><h2>Method</h2><p>Four choices that keep the model honest about the future and useful to the business.</p></div>
  <div class="timeline reveal">
    <div class="tstep"><span class="n">1</span><h3>Split by time</h3><p>Train on the past, tune on the following weeks, test on the most recent. Fraud tactics drift; a random split would flatter the model.</p></div>
    <div class="tstep"><span class="n">2</span><h3>Learn from history</h3><p>Card velocity, time since last use and amount versus usual, computed only from earlier transactions, so nothing leaks from the future.</p></div>
    <div class="tstep"><span class="n">3</span><h3>Calibrate</h3><p>Turn scores into real probabilities, so “8%” means about 8 in 100 such transactions turn out to be fraud.</p></div>
    <div class="tstep"><span class="n">4</span><h3>Decide in dollars</h3><p>Review when P(fraud) × (amount + chargeback fee) exceeds the review fee. A $20 and a $2,000 purchase get different bars.</p></div>
  </div>
</div></section>

<section class="s" id="api"><div class="wrap">
  <div class="shead reveal"><h2>Use the API</h2><p>Send a transaction as JSON; get back a decision, a calibrated probability and reasons.
  Inputs are validated, and bad requests get a clear 422.</p></div>
  <div class="api reveal">
    <div><ul class="eps">
      <li><code>POST /predict</code><span>Score one transaction, with reasons</span></li>
      <li><code>POST /predict/batch</code><span>Up to 1,000 transactions</span></li>
      <li><code>GET /model-info</code><span>Version, decision policy, test metrics</span></li>
      <li><code>GET /api/summary</code><span>The numbers behind this page</span></li>
      <li><code>GET /health</code><span>Liveness and model status</span></li>
    </ul><a class="btn primary" href="/docs">Open interactive docs</a></div>
    <div class="code"><button type="button" id="copy">Copy</button><pre id="curl"></pre></div>
  </div>
</div></section>

<footer><div class="wrap"><div><b>Fraud Decisioning</b> · calibrated, explained, priced in dollars.</div><div id="f-model" class="note">Model –</div></div></footer>
<div class="tip" id="tip"></div>

<script>
{
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
const money = v => v == null || isNaN(v) ? "–" : "$" + (Math.abs(v) >= 10000 ? (v / 1000).toFixed(1) + "k" : Math.round(v).toLocaleString());
const FMT = {pct0: v => Math.round(100 * v) + "%", dec2: v => v.toFixed(2), money, int: v => Math.round(v).toLocaleString()};
const tip = $("tip");
const showTip = (e, html) => { tip.innerHTML = html; tip.style.opacity = 1; tip.style.left = (e.clientX + 14) + "px"; tip.style.top = (e.clientY + window.scrollY - 34) + "px"; };
const hideTip = () => tip.style.opacity = 0;

// reveal + count-up + bar growth when things scroll into view
const io = new IntersectionObserver(es => es.forEach(e => {
  if (!e.isIntersecting) return;
  e.target.classList.add("in");
  e.target.querySelectorAll("[data-w]").forEach(i => i.style.width = i.dataset.w);
  io.unobserve(e.target);
}), {threshold: 0.15});
document.querySelectorAll(".reveal").forEach(el => io.observe(el));
const countUp = (el, to, fmt) => {
  if (reduce || to == null) { el.textContent = to == null ? "–" : FMT[fmt](to); return; }
  const t0 = performance.now(), d = 1400;
  const step = t => { const k = Math.min(1, (t - t0) / d), e = 1 - Math.pow(1 - k, 3); el.textContent = FMT[fmt](to * e); if (k < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
};
const bars = (el, rows, opts = {}) => {
  const max = Math.max(...rows.map(r => r.value), 1e-9);
  el.innerHTML = rows.map(r => `<div class="row ${r.cls || ""}"><span class="lab">${esc(r.label)}</span><div class="bar"><i data-w="${(100 * r.value / max).toFixed(1)}%"></i></div><span class="v">${esc(r.text)}</span></div>`).join("");
  const host = el.closest(".reveal");
  if (!host || host.classList.contains("in") || reduce) el.querySelectorAll("[data-w]").forEach(i => i.style.width = i.dataset.w);
};

// ---------------- charts drawn at real pixel size
function lineChart(el, pts, o) {
  const draw = () => {
    const W = el.clientWidth, H = el.clientHeight, m = {l: 52, r: 30, t: 12, b: 34};
    if (!W || !pts.length) return;
    const xs = pts.map(p => o.x(p)), ys = pts.map(p => o.y(p));
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = o.y0 ?? Math.min(...ys), y1 = Math.max(...ys) * 1.05;
    const X = v => m.l + (W - m.l - m.r) * (v - x0) / ((x1 - x0) || 1), Y = v => H - m.b - (H - m.t - m.b) * (v - y0) / ((y1 - y0) || 1);
    const path = pts.map((p, i) => (i ? "L" : "M") + X(o.x(p)).toFixed(1) + " " + Y(o.y(p)).toFixed(1)).join(" ");
    const area = path + ` L${X(xs[xs.length - 1])} ${H - m.b} L${X(xs[0])} ${H - m.b} Z`;
    const yt = [0, .25, .5, .75, 1].map(k => y0 + k * (y1 - y0));
    let s = `<svg viewBox="0 0 ${W} ${H}">` + yt.map(v => `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#22304d"/><text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end" font-size="11.5" fill="#8b97b2">${esc(o.yfmt(v))}</text>`).join("");
    (o.xticks || []).forEach(t => { if (t >= x0 && t <= x1) s += `<text x="${X(t)}" y="${H - 12}" text-anchor="middle" font-size="11.5" fill="#8b97b2">${esc(o.xfmt(t))}</text>`; });
    s += `<defs><linearGradient id="ga${el.id}" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="${o.color}" stop-opacity=".22"/><stop offset="1" stop-color="${o.color}" stop-opacity="0"/></linearGradient></defs>`;
    s += `<path d="${area}" fill="url(#ga${el.id})"/><path class="ln" d="${path}" fill="none" stroke="${o.color}" stroke-width="2.4" stroke-linejoin="round"/>`;
    (o.marks || []).forEach(mk => { s += `<circle cx="${X(o.x(mk))}" cy="${Y(o.y(mk))}" r="6.5" fill="${mk.color}" stroke="#0a1020" stroke-width="2"/><text x="${X(o.x(mk)) + 10}" y="${Y(o.y(mk)) - 10}" font-size="12.5" font-weight="600" fill="#eaf0fa">${esc(mk.label)}</text>`; });
    s += `<line id="hv${el.id}" y1="${m.t}" y2="${H - m.b}" stroke="#eaf0fa" stroke-dasharray="3 3" opacity="0"/></svg>`;
    el.innerHTML = s;
    const ln = el.querySelector(".ln");
    if (!reduce && !el.dataset.drawn) { const L = ln.getTotalLength(); ln.style.strokeDasharray = L; ln.style.strokeDashoffset = L; ln.getBoundingClientRect(); ln.style.transition = "stroke-dashoffset 1.8s cubic-bezier(.2,.8,.2,1)"; ln.style.strokeDashoffset = 0; el.dataset.drawn = 1; }
    const svg = el.querySelector("svg"), hv = el.querySelector("#hv" + el.id);
    svg.onmousemove = e => {
      const r = svg.getBoundingClientRect(), px = e.clientX - r.left;
      let best = 0, bd = 1e9; xs.forEach((v, i) => { const d = Math.abs(X(v) - px); if (d < bd) { bd = d; best = i; } });
      hv.setAttribute("x1", X(xs[best])); hv.setAttribute("x2", X(xs[best])); hv.setAttribute("opacity", .5);
      showTip(e, o.tip(pts[best]));
    };
    svg.onmouseleave = () => { hv.setAttribute("opacity", 0); hideTip(); };
  };
  new ResizeObserver(draw).observe(el);
}

// ---------------- results
fetch("/api/summary").then(r => r.ok ? r.json() : null).then(S => {
  if (!S) return;
  const h = S.headline || {};
  const vals = {savings: h.savings_pct == null ? null : h.savings_pct / 100, pr_auc: h.pr_auc, recall: h.recall, precision: h.precision,
                cost_none: h.cost_without_model, cost_model: h.cost_with_model, reviews: h.reviews,
                saved: h.cost_without_model == null ? null : h.cost_without_model - h.cost_with_model};
  document.querySelectorAll("[data-count]").forEach(el => {
    const go = () => countUp(el, vals[el.dataset.count], el.dataset.fmt);
    const o = new IntersectionObserver(es => { if (es[0].isIntersecting) { go(); o.disconnect(); } }, {threshold: .3}); o.observe(el);
  });
  if (S.data && S.data.source === "synthetic") $("r-intro").textContent += " Shown on synthetic data with the IEEE-CIS schema.";

  const short = p => p.replace("Approve everything (no model)", "No model: approve everything").replace(/Amount-aware rule.*/, "Amount-aware rule (deployed)")
                      .replace(/Cost-optimal threshold/, "Best single threshold").replace(/F1-optimal threshold/, "F1-optimal threshold");
  const pol = (S.policies || []).filter(p => !p.policy.startsWith("Review everything"));
  const minc = Math.min(...pol.map(p => p.total_cost));
  bars($("c-pol"), pol.map(p => ({label: short(p.policy), value: p.total_cost, text: money(p.total_cost),
        cls: p.total_cost === minc ? "hi" : p.policy.startsWith("Approve") ? "bad" : ""})));
  bars($("c-mod"), (S.comparison || []).map((m, i) => ({label: m.model, value: m.test_pr_auc || 0, text: (m.test_pr_auc || 0).toFixed(3), cls: i === 0 ? "hi" : ""})));
  bars($("c-imp"), (S.importance || []).map((x, i) => ({label: x.label, value: x.value, text: "", cls: i < 3 ? "hi" : ""})));

  const curve = S.cost_curve || [];
  if (curve.length > 5) {
    const t = S.model && S.model.threshold, best = curve.reduce((a, b) => b.cost < a.cost ? b : a, curve[0]);
    lineChart($("c-curve"), curve.filter(p => p.threshold > 0), {x: p => Math.log10(p.threshold), y: p => p.cost, y0: 0, color: "#3ab7f0",
      xticks: [-4, -3, -2, -1, 0], xfmt: v => v === 0 ? "1" : "10^" + v, yfmt: v => money(v),
      marks: [{...best, color: "#2fd39a", label: `lowest cost at ${best.threshold.toFixed(3)}`}],
      tip: p => `threshold <b>${p.threshold.toFixed(4)}</b><br>cost <b>${money(p.cost)}</b> · ${p.flagged.toLocaleString()} reviews`});
  } else { $("curve-card").style.display = "none"; }

  const sl = (S.drift && S.drift.slices) || [];
  if (sl.length) {
    lineChart($("c-drift"), sl.map((s, i) => ({...s, i})), {x: p => p.i, y: p => p.pr_auc || 0, y0: 0, color: "#2fd39a",
      xticks: sl.map((_, i) => i), xfmt: i => "slice " + (i + 1), yfmt: v => v.toFixed(2),
      tip: p => `${esc(p.slice)}<br>PR-AUC <b>${(p.pr_auc || 0).toFixed(3)}</b> · score PSI ${p.score_psi}`});
    const maxpsi = Math.max(...sl.map(s => s.score_psi || 0));
    $("drift-note").textContent = maxpsi < 0.1 ? `Scores stable: largest drift (PSI) ${maxpsi.toFixed(3)}, under the 0.1 watch line.` : `Score drift up to PSI ${maxpsi.toFixed(2)}: worth investigating.`;
  }

  const segs = S.segments || [], groups = [...new Set(segs.map(s => s.segment))];
  const pal = ["#3ab7f0", "#ff4d6d", "#f5b942", "#2fd39a", "#a78bfa", "#f472b6"];
  $("c-seg").innerHTML = groups.map(g => `<div><h4>${esc(g)}</h4><div class="dots">${segs.filter(s => s.segment === g).map((s, i) =>
      `<span style="left:${(100 * s.recall).toFixed(1)}%;background:${pal[i % pal.length]}" data-t="${esc(s.value)}: ${Math.round(100 * s.recall)}% caught · ${s.frauds} frauds · ${money(s.missed_dollars)} missed"></span>`).join("")}</div></div>`).join("")
    + `<div class="axis"><span>0% caught</span><span>50%</span><span>100%</span></div>`;
  $("c-seg").querySelectorAll("span[data-t]").forEach(d => { d.onmousemove = e => showTip(e, esc(d.dataset.t)); d.onmouseleave = hideTip; });

  const figs = S.figures || [];
  const show = i => { const f = figs[i];
    document.querySelectorAll("#g-tabs button").forEach((b, j) => b.setAttribute("aria-selected", String(i === j)));
    $("g-shot").innerHTML = `<img src="/figures/${encodeURIComponent(f.name)}.png" alt="${esc(f.title)}"><p>${esc(f.caption)}</p>`; };
  $("g-tabs").innerHTML = figs.map((f, i) => `<button type="button" role="tab" aria-selected="false" data-i="${i}">${esc(f.title)}</button>`).join("");
  $("g-tabs").addEventListener("click", e => { const b = e.target.closest("button"); if (b) show(+b.dataset.i); });
  if (figs.length) show(0); else $("g-tabs").closest(".card").style.display = "none";
  const m = S.model || {};
  $("f-model").textContent = `Model ${m.version || "–"} · ${m.label || m.engine || ""} · ${m.calibration || ""} calibration · ${m.policy === "amount_aware" ? "amount-aware rule" : "threshold rule"}`;
}).catch(() => {});

// ---------------- live ledger: simulated transactions, scored by the real model
const R = (a, b) => a + Math.random() * (b - a);
const pick = a => a[Math.floor(Math.random() * a.length)];
const PRODUCTS = {W: "Retail goods", C: "Digital goods", H: "Services", R: "Travel", S: "Subscriptions"};
function makeTx() {
  const k = Math.random();
  if (k < .72) return {TransactionAmt: +Math.exp(R(2.4, 5.2)).toFixed(2), ProductCD: pick(["W", "W", "W", "H", "R"]), card6: pick(["debit", "debit", "credit"]),
    P_emaildomain: pick(["gmail.com", "yahoo.com", "hotmail.com", "icloud.com"]), DeviceType: pick(["desktop", "mobile"]), D1: Math.round(R(30, 600)),
    card1_n_24h: pick([0, 0, 0, 1]), card1_secs_since_prev: Math.round(R(36e3, 2e6)), card1: Math.round(R(1000, 18000))};
  if (k < .9) return {TransactionAmt: +R(120, 600).toFixed(2), ProductCD: pick(["C", "C", "W"]), card6: "credit", P_emaildomain: pick(["anonymous.com", "protonmail.com"]),
    DeviceType: "mobile", D1: pick([0, 0, 1, 3]), card1_n_24h: pick([2, 3, 4, 6]), card1_secs_since_prev: Math.round(R(60, 1800)), card1: Math.round(R(1000, 18000))};
  return {TransactionAmt: +R(800, 3000).toFixed(2), ProductCD: pick(["W", "H"]), card6: "credit", P_emaildomain: pick(["outlook.com", "protonmail.com", "gmail.com"]),
    DeviceType: "mobile", D1: pick([0, 1, 2, 30]), card1_n_24h: pick([0, 1, 2]), card1_secs_since_prev: Math.round(R(300, 9000)), card1: Math.round(R(1000, 18000))};
}
async function runLedger() {
  const txs = Array.from({length: 40}, makeTx);
  let preds;
  try {
    const r = await fetch("/predict/batch", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({transactions: txs, explain: false})});
    if (!r.ok) throw 0; preds = await r.json();
  } catch { $("lrows").innerHTML = '<p class="note" style="padding:14px 0;color:#9e938a">Start the API to see live decisions.</p>'; return; }
  let i = 0, n = 0, rv = 0, saved = 0;
  const clock = new Date(); clock.setHours(14, 2, 0);
  const add = () => {
    const tx = txs[i % txs.length], p = preds[i % preds.length]; i++;
    clock.setSeconds(clock.getSeconds() + Math.round(R(4, 40)));
    const review = p.decision === "review", risk = p.fraud_probability;
    n++; if (review) { rv++; saved += Math.max(0, p.expected_loss_if_approved - p.review_cost); }
    const color = risk > .5 ? "#ff4d6d" : risk > .1 ? "#f5b942" : "#2fd39a";
    const row = document.createElement("div"); row.className = "lrow";
    row.innerHTML = `<span class="t">${clock.toTimeString().slice(0, 8)}</span><span>${esc(PRODUCTS[tx.ProductCD])}<br><span class="note" style="color:#8a8079">${esc(tx.card6)} · ${esc(tx.DeviceType)}</span></span>
      <span class="a">$${tx.TransactionAmt.toLocaleString(undefined, {minimumFractionDigits: 2})}</span><div class="rbar"><i style="background:${color}"></i></div>
      <span class="tag ${review ? "rv" : "ok"}">${review ? "Review" : "Approve"}</span>`;
    const rows = $("lrows"); rows.prepend(row);
    requestAnimationFrame(() => row.querySelector(".rbar i").style.width = Math.max(3, 100 * risk) + "%");
    while (rows.children.length > 7) rows.lastChild.remove();
    $("l-n").textContent = n.toLocaleString(); $("l-r").textContent = rv.toLocaleString(); $("l-s").textContent = money(saved);
  };
  for (let k = 0; k < 6; k++) add();
  if (!reduce) setInterval(add, 1700);
}
runLedger();

// ---------------- live scoring
const presets = {
  normal: {TransactionAmt: 64.5, ProductCD: "W", card6: "debit", card4: "visa", P_emaildomain: "gmail.com", DeviceType: "desktop", D1: 412, card1_n_24h: 0, minutes_since_prev: 5200, card1: 9500},
  burst: {TransactionAmt: 349, ProductCD: "C", card6: "credit", card4: "visa", P_emaildomain: "anonymous.com", DeviceType: "mobile", D1: 0, card1_n_24h: 4, minutes_since_prev: 9, card1: 9500},
  newcard: {TransactionAmt: 1899, ProductCD: "W", card6: "credit", card4: "mastercard", P_emaildomain: "protonmail.com", DeviceType: "mobile", D1: 1, card1_n_24h: 1, minutes_since_prev: 75, card1: 15320},
};
const f = $("f"), V = $("verdict"), RS = $("reasons");
const fill = key => { for (const [k, v] of Object.entries(presets[key])) if (f.elements[k]) f.elements[k].value = v;
  document.querySelectorAll("[data-p]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.p === key))); };
document.querySelectorAll("[data-p]").forEach(b => b.addEventListener("click", () => { fill(b.dataset.p); f.requestSubmit(); }));
fill("normal");
const TEXT = ["ProductCD", "card4", "card6", "P_emaildomain", "DeviceType"];
const gauge = p => {
  const k = Math.min(1, Math.max(0, p)), L = Math.PI * 110, deg = -90 + 180 * k;
  return `<svg viewBox="0 0 260 150" role="img" aria-label="Fraud probability ${(100 * p).toFixed(1)} percent">
    <defs><linearGradient id="gg" x1="0" x2="1"><stop offset="0" stop-color="#2fd39a"/><stop offset=".5" stop-color="#f5b942"/><stop offset="1" stop-color="#ff4d6d"/></linearGradient>
    <filter id="glow"><feGaussianBlur stdDeviation="4" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>
    <path d="M20 130 A110 110 0 0 1 240 130" fill="none" stroke="#1c2742" stroke-width="18" stroke-linecap="round"/>
    <path class="arc" d="M20 130 A110 110 0 0 1 240 130" fill="none" stroke="url(#gg)" stroke-width="18" stroke-linecap="round" filter="url(#glow)" stroke-dasharray="${L}" stroke-dashoffset="${L}"/>
    ${[0, .25, .5, .75, 1].map(t => { const a = Math.PI * (1 - t); return `<line x1="${130 + 92 * Math.cos(a)}" y1="${130 - 92 * Math.sin(a)}" x2="${130 + 84 * Math.cos(a)}" y2="${130 - 84 * Math.sin(a)}" stroke="#8b97b2" stroke-width="1.5"/>`; }).join("")}
    <g class="needle" style="transform-origin:130px 130px;transform:rotate(-90deg);transition:transform 1.1s cubic-bezier(.3,1.4,.5,1)"><line x1="130" y1="130" x2="130" y2="40" stroke="#eaf0fa" stroke-width="4" stroke-linecap="round"/></g>
    <circle cx="130" cy="130" r="9" fill="#eaf0fa"/></svg>`;
};
f.addEventListener("submit", async e => {
  e.preventDefault();
  const body = {};
  for (const [k, v] of new FormData(f).entries()) { if (v === "") continue;
    if (k === "minutes_since_prev") { body.card1_secs_since_prev = Number(v) * 60; continue; }
    body[k] = TEXT.includes(k) ? v : Number(v); }
  try {
    const r = await fetch("/predict", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    const j = await r.json();
    if (!r.ok) { const msg = Array.isArray(j.detail) ? j.detail.map(d => `${(d.loc || []).slice(-1)[0]}: ${d.msg}`).join("; ") : j.detail;
      V.innerHTML = `<span class="pill review">Request rejected</span><p>${esc(msg)}</p>`; RS.innerHTML = ""; return; }
    const p = j.fraud_probability, rev = j.decision === "review", loss = j.expected_loss_if_approved, fee = j.review_cost, sc = Math.max(loss, fee, 1);
    V.innerHTML = gauge(p) + `<span class="pill ${rev ? "review" : "approve"}">${rev ? "Send to review" : "Approve"}</span>
      <div class="big">${(100 * p).toFixed(p < .01 ? 2 : 1)}%</div><div class="note">probability of fraud</div>
      <div class="money"><div class="row"><span>Expected loss if approved</span><span class="v">$${loss.toFixed(2)}</span><div class="bar"><i data-w="${100 * loss / sc}%" style="background:#ff4d6d"></i></div></div>
      <div class="row"><span>Cost of a review</span><span class="v">$${fee.toFixed(2)}</span><div class="bar"><i data-w="${100 * fee / sc}%" style="background:#3ab7f0"></i></div></div></div>`;
    const mx = Math.max(...j.reasons.map(x => Math.abs(x.contribution)), 1e-9);
    RS.innerHTML = j.reasons.map(x => { const up = x.contribution > 0, w = (49 * Math.abs(x.contribution) / mx).toFixed(1);
      return `<li><span>${esc(x.label)}<small>${up ? "pushes toward fraud" : "pushes toward safe"}</small></span><div class="div"><i data-w="${w}%" style="${up ? "left:50%" : "right:50%"};background:${up ? "#ff4d6d" : "#2fd39a"}"></i></div></li>`; }).join("");
    requestAnimationFrame(() => requestAnimationFrame(() => {
      V.querySelector(".needle").style.transform = `rotate(${-90 + 180 * Math.min(1, p)}deg)`;
      const arc = V.querySelector(".arc"); arc.style.transition = reduce ? "none" : "stroke-dashoffset 1.1s cubic-bezier(.2,.8,.2,1)";
      arc.style.strokeDashoffset = Math.PI * 110 * (1 - Math.min(1, p));
      document.querySelectorAll("#verdict [data-w], #reasons [data-w]").forEach(i => i.style.width = i.dataset.w);
    }));
  } catch { V.innerHTML = '<div class="empty">Couldn\'t reach the API.</div>'; }
});
f.requestSubmit();

// ---------------- API snippet
const host = location.origin && location.origin.startsWith("http") ? location.origin : "http://localhost:8000";
$("curl").textContent = `curl -X POST ${host}/predict \\
  -H "Content-Type: application/json" \\
  -d '{
    "TransactionAmt": 349,
    "ProductCD": "C",
    "card6": "credit",
    "P_emaildomain": "anonymous.com",
    "DeviceType": "mobile",
    "D1": 0,
    "card1_n_24h": 4,
    "card1_secs_since_prev": 540
  }'`;
$("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("curl").textContent); $("copy").textContent = "Copied"; } catch { $("copy").textContent = "Select and copy"; }
  setTimeout(() => $("copy").textContent = "Copy", 1600);
});
}
</script>
</body>
</html>"""
