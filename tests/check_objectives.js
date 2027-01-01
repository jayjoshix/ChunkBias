// Evaluate in docs/objectives.html after loading the file offline.
(() => {
  const check=(condition, label)=>{if(!condition)throw new Error(label)};
  const node=id=>document.getElementById(id);
  const change=(id,v)=>{
    node(id).value=v;
    node(id).dispatchEvent(new Event('change'));
    check(document.documentElement.scrollWidth<=innerWidth,id+' overflow');
    check(!/NaN|Infinity|undefined/.test(document.body.innerText),id+' bad value');
  };
  check(node('pooled').textContent==='2.166667','fixture');
  check(node('provided').textContent==='2','uniform');
  check(node('tails').innerText.includes('16.76%'),'SO-101');
  check(node('schedule').innerText.includes('29.43%'),'random');
  check(node('rules').innerText.includes('210,656'),'collateral');
  for (const opt of node('fixture').options){
    change('fixture',opt.value);
    for (const cell of node('grid').children){
      cell.click();
      check(cell.getAttribute('aria-pressed')==='true','selection');
    }
  }
  change('fixture','masked');
  check(node('metrics').innerText.includes('0.166667'),'occurrence');
  for (const d of ['so101','pack','tape'])for (const h of [10,30,50])for(const b of [1,8,32]){
    change('dataset',d);change('h',h);change('b',b);
  }
  check(node('tails').innerText.includes('3.80%'),'tape');
  for(const id of ['region','local','veto'])for(const opt of node(id).options)change(id,opt.value);
  change('veto','10');
  check(node('rules').innerText.includes('2,399'),'short veto');
  return true;
})()
