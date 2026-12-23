// Run in the standalone report after load, with no network access.
(() => {
  const node = id => document.getElementById(id);
  const set = (id, v, event = 'change') => {
    node(id).value = v;
    node(id).dispatchEvent(new Event(event));
  };
  const check = (test, message) => { if (!test) throw Error(message); };
  const contains = (id, s) => check(node(id).textContent.includes(s), id + ' expected ' + s);
  const count = n => n.toLocaleString('en-US');
  const two = v => v == null ? '—' : v.toFixed(2);
  const times = v => v == null ? '—' : two(v) + '×';
  const options = id => [...node(id).options].map(o => o.value);
  let pairs = 0, curves = 0, targets = 0;
  contains('caseResult', '48 contributing windows');
  contains('caseResult', '47 earlier');
  contains('caseNote', '52 masked policy');
  const pairsAtTen = eventStudy.data['100/masked'].pairs[10];
  const label = '1<em>test</em>';
  pairsAtTen[label] = pairsAtTen.all;
  window.renderEvents();
  contains('byLength', label);
  check(!node('byLength').querySelector('em'), 'group names must render as text');
  delete pairsAtTen[label];
  window.renderEvents();
  const episode = eventStudy.case;
  const labels = Array(episode.length).fill(-1);
  episode.human_half_open.forEach(([a,b],i) => labels.fill(i,a,b));
  for (const horizon of options('eventK')) {
    set('eventK', horizon);
    check(node('timeline').children.length === +horizon, 'old timeline');
    for (const mode of options('eventMode')) {
      set('caseMode', mode);
      const study = eventStudy.data[horizon + '/' + mode];
      const expected = Array.from(labels, () => []);
      for (let i = 0; i < labels.length; ++i) {
        if (labels[i] < 0) continue;
        const seq = labels.slice(i,i + Number(horizon));
        if (mode === 'strict' && (seq.length !== +horizon || seq.includes(-1))) continue;
        for (const [d,id] of seq.entries()) {
          if (mode === 'stop' && id < 0) break;
          if (id >= 0) expected[i+d].push(i);
        }
      }
      for (const t of [0,644,645,746,794,840,841,892,893,894,950,980,981,1074,1075,1274,1275]) {
        set('target',t);
        contains('caseResult', expected[t].length + ' contributing windows');
        contains('caseResult', expected[t].filter(i=>labels[i] !== labels[t]).length + ' earlier');
        if (expected[t].length) {
          check(options('windowStart').join() === expected[t].join(), 'start list '+t);
          set('windowStart',expected[t].at(-1));
          contains('caseExtent', 'offset ' + (t-expected[t].at(-1)));
        } else check(node('windowStart').disabled, 'unsupported');
        targets++;
      }
      set('scrub',893,'input');
      for (const obj of options('eventWeight')) {
        set('eventWeight',obj);
        for (const width of options('edgeWidth')) {
          set('rankWidth',width);
          const p = study.pairs[width].all;
          contains('pairBars',two(p.first/(width*p.runs)));
          contains('pairBars',two(p.last/(width*p.runs)));
          contains('edgeResult',times(p.ratio));
          contains('eventMass',times(obj === 'ordinary' ? p.ratio : p[obj][2]));
          contains('eventSupport',count(p.runs));
          for (const metric of ['ratio','mass']) {
            set('rankMetric',metric);
            const cards = node('byTask').children;
            check(cards.length === 9,'task rows');
            for (const row of [...cards,...node('byLength').children]) {
              const label = row.querySelector('span').firstChild.textContent;
              const q = study.pairs[width][label];
              const value = metric === 'ratio' || obj === 'ordinary' ? q.ratio : q[obj][2];
              check(row.querySelector('b').textContent === times(value),label);
            }
          }
          pairs++;
        }
        for (const [key,g] of Object.entries(study.curves)) {
          const [align,cohort] = key.split('/');
          set('align',align);
          set('cohort',cohort);
          for (const avg of [0,1]) {
            set('average',avg);
            const i = (curves*7) % g.raw.length;
            set('probe',i,'input');
            const [n,a,c,x] = g.raw[i];
            contains('eventReadout', count(n)+' runs · '+count(a)+' actions');
            contains('eventReadout', count(x)+' of '+count(c));
            const v = avg && g.runs ? g.runs[i] : a ? c/a : null;
            contains('eventReadout',two(v)+' mean appearances');
            const mass = g[obj === 'ordinary' ? 'uniform-source-actions' : obj][i];
            contains('eventReadout','→ '+two(Array.isArray(mass) ? mass[avg] : mass));
            check(!/NaN|undefined|Infinity|null/.test(node('events').textContent),key);
            curves++;
          }
        }
      }
    }
  }
  node('resetCase').click();
  contains('caseResult','47 earlier');
  for (const button of [...node('gridK').children].map(b=>b.dataset.k)) {
    node('gridK').querySelector('[data-k="'+button+'"]').click();
    check(node('caseK').value === button,'horizon control');
  }
  check(document.documentElement.scrollWidth <= window.innerWidth,'overflow');
  return {pairs,curves,targets};
})()
