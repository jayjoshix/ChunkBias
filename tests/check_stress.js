// Run in docs/stress.html after loading offline.
(() => {
  const el=id=>document.getElementById(id);
  const check=(ok, label)=>{if (!ok) throw new Error(label)};
  const change=(id, value)=>{
    el(id).value=value;
    el(id).dispatchEvent(new Event("change"));
  };
  check(el("ratio").textContent==="14.84×","occurrence");
  check(el("lead").textContent.includes("412,341"),"turnover");
  for(const v of ["386,050","383,745","6,361","6,338","22,258","19,930"])
    check(el("composition").textContent.includes(v),"composition "+v);
  check(el("overlap").textContent.includes("94.171%"),"pair weight overlap");
  const count=kind=>el("matrices").querySelectorAll("td."+kind).length;
  check(count("new_ph")===3 && count("new_hp")===3 && count("lost")===8,"matrices");
  change("toyK","1");
  check(count("new_pp")===2 && count("shared")===6 && count("lost")===2,"horizon one");
  change("toyK","4");
  change("obj","window");
  check(el("ratio").textContent==="36.37×","window");
  change("obj","source");
  check(el("ratio").textContent==="1.00×","source");
  change("mode","mask");
  check(el("loss").textContent.includes("5,488"),"empty");
  change("obj","occurrence");
  change("mode","coupled");
  change("task","plug_charger_into_power_strip");
  check(el("ratio").textContent==="66.93×","charger");
  change("task","");
  change("pop","grid");
  check(el("ratio").textContent==="15.15×","grid");
  change("limit","0.5%");
  check(el("reverse").textContent.includes("−4"),"crossing");
  el("heat").querySelector('[data-h="8"][data-d="3"]').click();
  check(el("mag").value==="3" && el("h").value==="8","heat");
  for (const m of el("mode").options) {
    change("mode",m.value);
    check(!/NaN|Infinity/.test(document.body.innerText),m.value);
    check(document.documentElement.scrollWidth<=innerWidth,"overflow "+m.value);
    check(el("heat").querySelectorAll("button").length===70,"heatmap");
  }
  change("demo","-1");
  check(el("example").querySelector(".hot b").textContent==="1","example");
  return true;
})()
