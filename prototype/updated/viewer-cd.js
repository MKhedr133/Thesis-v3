"use strict";
/* Browser-only renderer: frozen development-fitted C/D, with optional explicitly exploratory reserved-test display. Never fits models. */
(function (root) {
  const NS = "http://www.w3.org/2000/svg";
  const KEYS = ["self_reported_mental_demand","age_group_old","median_product_search_duration_seconds","median_head_rotation_during_search_degrees"];
  const LABELS = [
    "Subjective mental demand rating",
    "Age group (0 younger, 1 older)",
    "Duration to locate a target product",
    "Median head rotation per search"
  ];
  const UNITS = ["/10","","s","°"];
  const COLORS = ["#3576a5","#228d85","#ae7c35"];
  const OUTPUT_TERMS = ["Very low","Low","Medium","High","Very high"];
  const linguisticLabel = value => String(value)
    .replace(/\bMental demand\b/gi,LABELS[0])
    .replace(/\bAge group\b/gi,LABELS[1])
    .replace(/\bTime to target\b/gi,LABELS[2])
    .replace(/\bHead turning\b/gi,LABELS[3])
    .replace(/\bMedium\b/g,"Intermediate")
    .replace(/\bmedium\b/g,"intermediate")
    .replace(/\bdifficulty term\b/gi,"difficulty level prediction is");
  function wrappedFeatureName(value,maxLength=23){
    const result=[];let line="";
    for(const word of value.split(/\s+/)){
      if(line && (line.length+1+word.length)>maxLength){
        result.push(line);line=word;
      }else line=line?line+" "+word:word;
    }
    if(line)result.push(line);
    return result;
  }
  function plotBounds(grid, regression, prediction) {
    insist(grid.length>=3 && finite(regression) && finite(prediction),
      "incomplete prediction-axis inputs");
    const lower=Math.min(grid[0],regression,prediction);
    const upper=Math.max(grid[grid.length-1],regression,prediction);
    const pad=Math.max((upper-lower)*.04,.015);
    return {lower:lower-pad,upper:upper+pad};
  }
  const zoomStep = (value,action) => action==="reset"?1:
    Math.max(Math.min(.25,value),Math.min(3.2,value*(action==="in"?1.25:action==="out"?.8:1)));
  let currentTreeZoom=1;
  let treeFit=false;
  function treeDimensions(drawing,viewport){
    const [, , width,height]=drawing.getAttribute("viewBox").split(/\s+/).map(Number);
    // At native scale, the existing 11.4-unit split labels are 14.25 CSS px.
    const nativeWidth=width*1.25,nativeHeight=height*1.25;
    return {nativeWidth,fit:Math.min(1,
      Math.max(1,viewport.clientWidth-16)/nativeWidth,
      Math.max(1,viewport.clientHeight-16)/nativeHeight)};
  }
  function zoomTree(action) {
    const viewport=document.getElementById("cd-tree");
    const drawing=viewport.querySelector("svg");
    if(action==="fit")treeFit=true;
    else if(action!=="resize"){treeFit=false;currentTreeZoom=zoomStep(currentTreeZoom,action);}
    if(drawing){
      const {nativeWidth,fit}=treeDimensions(drawing,viewport);
      if(treeFit)currentTreeZoom=fit;
      const path = [...drawing.querySelectorAll("[data-original]")].map(el => el.getBBox());
      const left = Math.min(...path.map(r => r.x));
      const right = Math.max(...path.map(r => r.x+r.width));
      if (action === "path") {
        currentTreeZoom = Math.min(1.25, (viewport.clientWidth-24)/((right-left)*1.25),
          (viewport.clientHeight-24)/((Math.max(...path.map(r=>r.y+r.height))+12)*1.25));
      }
      drawing.style.width=Math.round(nativeWidth*currentTreeZoom)+"px";
      drawing.style.minWidth="0";
      drawing.style.maxWidth="none";
      if(action==="path"||action==="reset"||action==="fit"||(action==="resize"&&treeFit)){
        viewport.scrollLeft=action==="fit"||treeFit?0:Math.max(0,((left+right)*1.25*currentTreeZoom-viewport.clientWidth+16)/2);
        viewport.scrollTop=0;
      }
    }
    document.getElementById("cd-tree-zoom-value").textContent=
      Math.round(currentTreeZoom*100)+"%";
    return currentTreeZoom;
  }
  function installTreeExplorer(){
    document.getElementById("fit-path").onclick = () => {
      document.querySelectorAll("#cd-rule-list details").forEach(el => el.open = false);
      zoomTree("path");
    };
    const panel=document.getElementById("cd-tree-panel");
    const dialog=document.getElementById("cd-tree-dialog");
    const toggle=document.getElementById("cd-tree-expand");
    const viewport=document.getElementById("cd-tree");
    const parent=panel.parentNode, next=panel.nextSibling;
    let savedScroll=null,drag=null;
    toggle.addEventListener("click",()=>{
      if(dialog.open){dialog.close();return;}
      savedScroll={left:viewport.scrollLeft,top:viewport.scrollTop};
      dialog.append(panel);
      dialog.showModal();
      toggle.textContent="Close expanded view";
      toggle.setAttribute("aria-expanded","true");
      zoomTree("resize");
      toggle.focus({preventScroll:true});
    });
    dialog.addEventListener("close",()=>{
      parent.insertBefore(panel,next);
      toggle.textContent="Expand tree";
      toggle.setAttribute("aria-expanded","false");
      zoomTree("resize");
      if(savedScroll){viewport.scrollLeft=savedScroll.left;viewport.scrollTop=savedScroll.top;}
      savedScroll=null;
      toggle.focus({preventScroll:true});
    });
    viewport.addEventListener("pointerdown",event=>{
      if(drag||!event.isPrimary||event.button!==0||event.pointerType==="touch")return;
      const rect=viewport.getBoundingClientRect();
      // Leave native scrollbar interactions alone.
      if(event.clientX>=rect.left+viewport.clientLeft+viewport.clientWidth||
         event.clientY>=rect.top+viewport.clientTop+viewport.clientHeight)return;
      drag={id:event.pointerId,x:event.clientX,y:event.clientY,
        left:viewport.scrollLeft,top:viewport.scrollTop};
      viewport.setPointerCapture(event.pointerId);
      viewport.classList.add("is-panning");
      viewport.focus({preventScroll:true});
      event.preventDefault();
    });
    viewport.addEventListener("pointermove",event=>{
      if(!drag||drag.id!==event.pointerId)return;
      viewport.scrollLeft=drag.left+drag.x-event.clientX;
      viewport.scrollTop=drag.top+drag.y-event.clientY;
      event.preventDefault();
    });
    function stop(event){
      if(!drag||drag.id!==event.pointerId)return;
      drag=null;
      viewport.classList.remove("is-panning");
      if(viewport.hasPointerCapture(event.pointerId))viewport.releasePointerCapture(event.pointerId);
    }
    for(const type of ["pointerup","pointercancel","lostpointercapture"])
      viewport.addEventListener(type,stop);
  }
  const finite = v => typeof v === "number" && Number.isFinite(v);
  const near = (a,b,t=1e-8) => Math.abs(a-b)<=t;
  function insist(v,msg){if(!v)throw new Error("C/D development data: "+msg);}
  function f(v,n=3){return v===null?"Unavailable":Number(v).toLocaleString("en-GB",{maximumFractionDigits:n});}
  function html(tag,cls,txt){const x=document.createElement(tag);if(cls)x.className=cls;if(txt!==undefined)x.textContent=txt;return x;}
  function svg(tag,attrs,txt){const x=document.createElementNS(NS,tag);for(const [k,v] of Object.entries(attrs||{}))x.setAttribute(k,String(v));if(txt!==undefined)x.textContent=txt;return x;}
  function leavesOf(node,seen=new Set(),depth=0){
    insist(node&&depth<7,"invalid decision tree");
    if(Object.hasOwn(node,"leaf")){insist(Number.isInteger(node.leaf)&&!seen.has(node.leaf)&&finite(node.value),"invalid leaf");seen.add(node.leaf);return seen;}
    insist(KEYS.includes(node.feature)&&finite(node.threshold)&&node.left&&node.right,"invalid tree split");
    leavesOf(node.left,seen,depth+1);leavesOf(node.right,seen,depth+1);return seen;
  }
  function route(tree,values){
    const path=[];let n=tree;
    while(n){path.push(n);if(Object.hasOwn(n,"leaf"))return {leaf:n.leaf,path};
      const i=KEYS.indexOf(n.feature);insist(i>=0&&path.length<8,"invalid tree path");
      n=values[i]<=n.threshold?n.left:n.right;
    }throw new Error("Missing decision tree leaf");
  }
  // Mirrors the original MOD-19 five-term, equally spaced triangular/shoulder
  // output membership functions. The endpoints come from the saved fuzzy curve.
  // This is display geometry, not parameter fitting or an inferred patient label.
  function outputCategories(grid) {
    insist(Array.isArray(grid)&&grid.length>=3&&grid.every(finite)&&
      grid.every((value,index)=>index===0||value>grid[index-1])&&
      grid[0]<grid[grid.length-1],"invalid original output universe");
    const lo=grid[0],hi=grid[grid.length-1];
    const centres=Array.from({length:5},(_,i)=>lo+(hi-lo)*i/4);
    const names=OUTPUT_TERMS.map(linguisticLabel);
    const values=centres.map((centre,i)=>grid.map(x=>{
      if(i===0)return Math.max(0,Math.min(1,(centres[1]-x)/(centres[1]-centres[0])));
      if(i===4)return Math.max(0,Math.min(1,(x-centres[3])/(centres[4]-centres[3])));
      return Math.max(0,Math.min(
        (x-centres[i-1])/(centre-centres[i-1]),
        (centres[i+1]-x)/(centres[i+1]-centre)));
    }));
    return {centres,names,values};
  }
  function activeTreeRoutes(tree,rules) {
    const byLeaf=new Map(rules.filter(rule=>rule.activation>0).map(
      rule=>[rule.leaf,rule.activation]));
    const result=new Map();
    function propagate(node) {
      const strongest=Object.hasOwn(node,"leaf")?
        (byLeaf.get(node.leaf)||0):
        Math.max(propagate(node.left),propagate(node.right));
      result.set(node,strongest);
      return strongest;
    }
    propagate(tree);
    return result;
  }
  function centroid(x,y){
    insist(x.length===y.length&&x.length>=3,"invalid fuzzy curve");
    let a=0,m=0;
    for(let i=1;i<x.length;i++){const dx=x[i]-x[i-1];
      insist(finite(dx)&&dx>0&&finite(y[i])&&y[i]>=0&&y[i]<=1,"invalid curve coordinate");
      a+=dx*(y[i-1]+y[i])/2;m+=dx*(x[i-1]*y[i-1]+x[i]*y[i])/2;
    }return a>1e-12?m/a:null;
  }
  function validate(data){
    const exploratory = !!data && data.schema==="auditory-cd-exploratory-v1";
    if(exploratory)insist(data.population==="reserved_test_exploratory"&&
      data.testParticipantsDisplayed===2&&data.testParticipantsUsedForFitting===0&&
      data.participants===26&&data.observations===104,
      "exploratory P06/P07 provenance is incorrect");
    else insist(data&&data.schema==="auditory-cd-development-v1"&&data.population==="development"&&
      data.reservedTestParticipantsUsed===0&&data.participants===26&&data.observations===104,
      "incorrect development provenance");
    insist(Array.isArray(data.features)&&data.features.length===4&&
      data.features.every((v,i)=>v.key===KEYS[i]&&finite(v.maximum)&&v.maximum>0),"wrong four Auditory features");
    const ids=leavesOf(data.tree);insist(ids.size===8,"expected eight CART leaves");
    insist(Array.isArray(data.profiles)&&data.profiles.length===3,"expected three Sugeno clusters");
    data.profiles.forEach((p,i)=>insist(p.cluster===i+1&&finite(p.constant)&&
      Array.isArray(p.centre)&&p.centre.length===4&&p.centre.every(finite),"invalid profile"));
    const map=data.clusterMap;
    insist(map&&map.type==="pca-development"&&Array.isArray(map.points)&&map.points.length===104&&
      Array.isArray(map.centres)&&map.centres.length===3&&
      Array.isArray(map.explainedVariance)&&map.explainedVariance.length===2&&
      map.explainedVariance.every(v=>finite(v)&&v>=0&&v<=1),"invalid PCA map");
    const selectedPoints = exploratory ? map.selectedPoints : map.points;
    if(exploratory)insist(Array.isArray(selectedPoints)&&selectedPoints.length===8,
      "expected eight projected exploratory cases apart from the development cloud");
    for(const point of [...map.points,...map.centres,...selectedPoints])
      insist(finite(point.x)&&finite(point.y),"invalid projected point");
    for(const point of [...map.points,...selectedPoints])
      insist(Array.isArray(point.memberships)&&point.memberships.length===3&&
        point.memberships.every(v=>finite(v)&&v>=0&&v<=1)&&
        near(point.memberships.reduce((a,b)=>a+b,0),1),"invalid membership");
    insist(Array.isArray(data.cases)&&data.cases.length===8,"expected eight development example stages or exploratory test cases");
    const pairs=new Set();
    for(const obs of data.cases){
      insist((exploratory ? ["P06","P07"].includes(obs.example) :
        /^Development example [12]$/.test(obs.example))&&["0","2","6","10"].includes(obs.stage),"invalid case");
      const pair=obs.example+"|"+obs.stage;insist(!pairs.has(pair),"duplicate case");pairs.add(pair);
      insist(finite(obs.originalPrediction)&&Array.isArray(obs.measurements)&&obs.measurements.length===4&&
        obs.measurements.every(finite),"missing measurements");
      insist(Number.isInteger(obs.mapPointIndex)&&obs.mapPointIndex>=0&&
        obs.mapPointIndex<selectedPoints.length,"invalid selected point");
      const m=obs.mamdani,s=obs.sugeno;
      insist(m&&["OK","Unavailable"].includes(m.status)&&m.outputTerms===5&&
        route(data.tree,obs.measurements).leaf===m.crispLeaf&&
        Array.isArray(m.rules)&&m.rules.length===8,"invalid Mamdani case");
      insist(new Set(m.rules.map(r=>r.leaf)).size===8&&m.rules.every(r=>ids.has(r.leaf)&&finite(r.activation)&&
        r.activation>=0&&r.activation<=1&&typeof r.consequent==="string"&&typeof r.antecedent==="string"),"invalid rule strengths");
      if(m.status==="OK")insist(finite(m.prediction)&&m.outputCurve&&
        near(centroid(m.outputCurve.x,m.outputCurve.y),m.prediction,2e-4),"Mamdani centroid mismatch");
      else insist(m.prediction===null,"unavailable Mamdani prediction is not null");
      insist(s&&s.status==="OK"&&finite(s.prediction)&&Array.isArray(s.memberships)&&
        s.memberships.length===3&&Array.isArray(s.contributions)&&s.contributions.length===3,"invalid Sugeno case");
      s.memberships.forEach((u,i)=>insist(finite(u)&&u>=0&&u<=1&&
        near(u,selectedPoints[obs.mapPointIndex].memberships[i])&&
        near(s.contributions[i],u*data.profiles[i].constant),"Sugeno membership/contribution mismatch"));
      insist(near(s.memberships.reduce((a,b)=>a+b,0),1)&&
        near(s.contributions.reduce((a,b)=>a+b,0),s.prediction),"Sugeno weighted sum mismatch");
    }
    for(const label of (exploratory?["P06","P07"]:["Development example 1","Development example 2"]))
      for(const stage of ["0","2","6","10"])insist(pairs.has(label+"|"+stage),"missing stage in development case");
    return data;
  }
  function cards(id,obs,method){
    const x=obs[method],labels=["Regression model predicted difficulty level",
      "Surrogate model predicted difficulty level","Difference"];
    const values=[f(obs.originalPrediction),x.status==="OK"?f(x.prediction):"Unavailable",
      x.status==="OK"?(x.prediction<obs.originalPrediction?"−":"+")+f(Math.abs(x.prediction-obs.originalPrediction)):"—"];
    document.getElementById(id).replaceChildren(...labels.map((label,i)=>{
      const b=html("div","cd-score");b.append(html("small","",label),html("strong","",values[i]));return b;
    }));
  }
  function treeChart(tree,obs){
    const crispPath=new Set(route(tree,obs.measurements).path);
    const active=activeTreeRoutes(tree,obs.mamdani.rules);
    let leaves=0,depthMax=0;
    function place(n,depth){
      depthMax=Math.max(depthMax,depth);
      if(Object.hasOwn(n,"leaf"))return {node:n,x:118+leaves++*218,y:60+depth*134};
      const left=place(n.left,depth+1),right=place(n.right,depth+1);
      return {node:n,x:(left.x+right.x)/2,y:60+depth*134,left,right};
    }
    const root=place(tree,0),chart=svg("svg",{
      viewBox:"0 0 "+(leaves*218+18)+" "+(120+depthMax*134),
      role:"img",
      "aria-label":"Decision tree with the crisp route and every positively activated fuzzy rule route highlighted separately"
    });
    function leavesBelow(p) {
      return p.left ? [...leavesBelow(p.left), ...leavesBelow(p.right)] : [p.node.leaf];
    }
    function links(p){
      for(const q of [p.left,p.right].filter(Boolean)){
        const crisp=crispPath.has(p.node)&&crispPath.has(q.node);
        const strength=active.get(q.node)||0;
        const fuzzy=!crisp&&strength>0;
        const line=svg("path",{
          d:"M"+p.x+" "+(p.y+44)+" V"+((p.y+q.y)/2)+
            " H"+q.x+" V"+(q.y-44),
          fill:"none",
          stroke:crisp?"#714bc3":fuzzy?"#198a9c":"#c7d2de",
          opacity:crisp?1:fuzzy?(.58+.42*strength):.65,
          "stroke-width":crisp?4.4:fuzzy?(2.5+1.6*strength):1.8,
          "stroke-dasharray":fuzzy?"6 3":"none"
        });
        line.append(svg("title",{},crisp?"Crisp decision-tree route":
          fuzzy?"Activated fuzzy-rule route; strongest descendant activation "+f(strength,2):
            "Inactive rule route"));
        line.dataset.route = leavesBelow(q).join(" ");
        chart.append(line);
        links(q);
      }
    }
    function nodes(p){
      const leaf=Object.hasOwn(p.node,"leaf");
      const crisp=crispPath.has(p.node),strength=active.get(p.node)||0;
      const fuzzy=!crisp&&strength>0;
      const box=svg("rect",{
        x:p.x-102,y:p.y-44,width:204,height:88,rx:9,
        fill:crisp?"#eee7ff":fuzzy?"#eaf7f8":"#f3f6fa",
        stroke:crisp?"#7048bd":fuzzy?"#198a9c":"#c4d0dc",
        "stroke-width":crisp?2.5:fuzzy?2:1
      });
      const label=leaf?"Leaf "+p.node.leaf+
        (strength>0?" · "+f(strength,2):""):
        LABELS[KEYS.indexOf(p.node.feature)];
      const value=leaf?"Tree "+f(p.node.value):"≤ "+f(p.node.threshold);
      box.append(svg("title",{},leaf?
        "Tree leaf "+p.node.leaf+"; crisp output "+f(p.node.value)+
          "; fuzzy activation "+f(strength,3):
        label+"; threshold "+f(p.node.threshold)+
          "; observed "+f(obs.measurements[KEYS.indexOf(p.node.feature)])+
          "; strongest activated route "+f(strength,3)));
      const labelNode=svg("text",{
        x:p.x,y:leaf?p.y-8:p.y-24,"text-anchor":"middle",
        "font-size":leaf?12.4:11.4,"font-weight":600,fill:"#26354a"
      },leaf?label:undefined);
      if(!leaf)wrappedFeatureName(label).forEach((line,i)=>
        labelNode.append(svg("tspan",{x:p.x,dy:i===0?0:14},line)));
      box.dataset.route = leavesBelow(p).join(" ");
      if (crisp) box.dataset.original = "yes";
      chart.append(box,labelNode,
        svg("text",{x:p.x,y:p.y+31,"text-anchor":"middle",
          "font-size":12,fill:"#52677c"},value));
      if(p.left)nodes(p.left);
      if(p.right)nodes(p.right);
    }
    links(root);nodes(root);return chart;
  }
  function ruleList(obs){
    const rules=obs.mamdani.rules.filter(r=>r.activation>0).sort((a,b)=>b.activation-a.activation);
    if(!rules.length)return [html("p","hint","No activated rules. Mamdani result unavailable.")];
    return rules.map(rule=>{
      const item=html("details","cd-rule"),head=html("summary");
      item.dataset.leaf = rule.leaf;
      item.addEventListener("toggle", () => {
        if (!item.isConnected) return;
        const open = [...item.parentElement.querySelectorAll("details[open]")];
        document.querySelectorAll("#cd-tree [data-route]").forEach(el =>
          el.classList.toggle("route-match", open.some(r => el.dataset.route.split(" ").includes(r.dataset.leaf))));
      });
      head.append(html("span",null,"Leaf "+rule.leaf+" → "+linguisticLabel(rule.consequent)),
        html("strong",null,f(rule.activation,2)));
      const track=html("div","cd-track"),fill=html("div","cd-fill");
      fill.style.width=(rule.activation*100)+"%";track.append(fill);
      item.append(head,track,html("p","cd-rule-text",linguisticLabel(rule.antecedent)));
      return item;
    });
  }
  function outputChart(obs) {
    if(obs.mamdani.status!=="OK")
      return html("p","hint","Unavailable: no valid aggregated fuzzy output.");
    const curve=obs.mamdani.outputCurve,x=curve.x,y=curve.y;
    const categories=outputCategories(x);
    // Max aggregation makes the strongest positive rule(s) the clip limit
    // for each consequent. This explains the saved curve without refitting it.
    const caps=OUTPUT_TERMS.map(term=>{
      const rules=obs.mamdani.rules.filter(rule=>rule.consequent===term);
      const activation=Math.max(0,...rules.map(rule=>rule.activation));
      const leaves=rules.filter(rule=>activation>0&&rule.activation===activation)
        .map(rule=>rule.leaf).sort((a,b)=>a-b);
      const label=leaves.length ? (leaves.length===1?"Leaf ":"Leaves ")+leaves.join(", ") : "No active leaf";
      return {activation,label,lines:wrappedFeatureName(label,19)};
    });
    const extraHeight=(Math.max(...caps.map(cap=>cap.lines.length))-1)*13;
    const original=obs.originalPrediction,centroidScore=obs.mamdani.prediction;
    const bounds=plotBounds(x,original,centroidScore);
    const X=v=>48+694*(v-bounds.lower)/(bounds.upper-bounds.lower);
    const axisY=218,Y=v=>axisY-126*v;
    const xa=X(original),xb=X(centroidScore);
    const chart=svg("svg",{viewBox:"0 0 790 "+(333+extraHeight),role:"img",
      "aria-label":"Five output membership categories, combined fuzzy shape, regression prediction "+
        f(original)+" and Mamdani prediction "+f(centroidScore)+
        ". Difference "+(centroidScore>=original?"+":"−")+
        f(Math.abs(centroidScore-original))+" difficulty-level points. Category limits: "+
        categories.names.map((name,i)=>name+": "+caps[i].label).join("; ")+"."});
    chart.append(svg("title",{},
      "Original five fuzzy output categories, combined Mamdani membership and two model prediction markers"));
    chart.append(svg("line",{x1:48,y1:axisY,x2:742,y2:axisY,
      stroke:"#94a5b8","stroke-width":1.5}));
    chart.append(svg("text",{x:28,y:Y(1)+2,"text-anchor":"middle",
      fill:"#63788b","font-size":11},"1"));
    chart.append(svg("text",{x:28,y:axisY+2,"text-anchor":"middle",
      fill:"#63788b","font-size":11},"0"));
    const gap=Math.abs(xb-xa);
    if(gap>0.25)chart.append(svg("rect",{
      x:Math.min(xa,xb),y:56,width:gap,height:axisY-56,
      fill:"#c7d8f5",opacity:".42"
    }));
    const stride=Math.max(1,Math.floor((x.length-1)/350));
    function points(values) {
      const coords=[];
      for(let i=0;i<x.length;i+=stride)
        coords.push(X(x[i]).toFixed(2)+","+Y(values[i]).toFixed(2));
      if((x.length-1)%stride!==0)
        coords.push(X(x[x.length-1]).toFixed(2)+","+
          Y(values[values.length-1]).toFixed(2));
      return coords.join(" ");
    }
    // Show all five learned output sets before the aggregate.
    categories.values.forEach((values,i)=>{
      const line=svg("polyline",{
        points:points(values),fill:"none",
        stroke:"#9bb1c5","stroke-opacity":".85",
        "stroke-width":1.35,"stroke-dasharray":"4 4"
      });
      line.append(svg("title",{},categories.names[i]+" prediction-level category"));
      chart.append(line);
    });
    const combined=points(y);
    chart.append(svg("polygon",{
      points:X(x[0]).toFixed(2)+","+axisY+" "+combined+" "+
        X(x[x.length-1]).toFixed(2)+","+axisY,
      fill:"#7850c8","fill-opacity":".22"
    }));
    chart.append(svg("polyline",{
      points:combined,fill:"none",stroke:"#7147bf",
      "stroke-width":3.5,"stroke-linejoin":"round"
    }));
    chart.append(svg("line",{class:"cd-regression-marker",x1:xa,y1:34,x2:xa,y2:axisY,
      stroke:"#687a90","stroke-width":2,"stroke-dasharray":"5 5"}));
    chart.append(svg("line",{class:"cd-centroid-marker",x1:xb,y1:56,x2:xb,y2:axisY,
      stroke:"#a54410","stroke-width":3}));
    // Number-only markers: the legend identifies regression and centroid.
    chart.append(svg("text",{
      x:Math.max(80,Math.min(710,xa)),y:25,"text-anchor":"middle",
      fill:"#586a80","font-size":15,"font-weight":600
    },f(original)));
    chart.append(svg("text",{
      x:Math.max(80,Math.min(710,xb)),y:49,"text-anchor":"middle",
      fill:"#a54410","font-size":15,"font-weight":700
    },f(centroidScore)));
    for(let i=0;i<=4;i++){
      const value=bounds.lower+(bounds.upper-bounds.lower)*i/4,px=X(value);
      chart.append(svg("line",{x1:px,y1:axisY,x2:px,y2:axisY+6,
        stroke:"#94a5b8"}));
      chart.append(svg("text",{x:px,y:axisY+24,"text-anchor":"middle",
        fill:"#63788b","font-size":12},f(value,2)));
    }
    categories.centres.forEach((centre,i)=>{
      chart.append(svg("text",{x:X(centre),y:axisY+49,
        "text-anchor":"middle",fill:"#51677d","font-size":12,
        "font-weight":600},categories.names[i]));
      const label=svg("text",{class:"cd-category-leaves",x:X(centre),y:axisY+66,
        "text-anchor":"middle",fill:"#415870","font-size":11});
      caps[i].lines.forEach((line,j)=>{
        label.append(svg("tspan",{x:X(centre),dy:j?13:0},line));
      });
      label.append(svg("title",{},categories.names[i]+": "+caps[i].label+
        (caps[i].activation>0?" (activation "+f(caps[i].activation)+")":"")));
      chart.append(label);
    });
    chart.append(svg("text",{x:395,y:319+extraHeight,"text-anchor":"middle",
      fill:"#425e77","font-size":14,"font-weight":600},
      "Predicted difficulty level"));
    return chart;
  }
  function scatter(map,obs){
    const current=map.selectedPoints?map.selectedPoints[obs.mapPointIndex]:map.points[obs.mapPointIndex];
    const all=[...map.points,...map.centres,current],xmin=Math.min(...all.map(p=>p.x)),xmax=Math.max(...all.map(p=>p.x)),
      ymin=Math.min(...all.map(p=>p.y)),ymax=Math.max(...all.map(p=>p.y));
    const X=v=>60+670*(v-xmin)/Math.max(xmax-xmin,1e-8);
    const Y=v=>420-360*(v-ymin)/Math.max(ymax-ymin,1e-8);
    const chart=svg("svg",{viewBox:"0 0 790 445",role:"img",
      "aria-label":"PCA overview fitted on 104 development Auditory observations, three training cluster centres and the current session"});
    chart.append(svg("line",{x1:60,y1:420,x2:730,y2:420,stroke:"#9baabb"}),
      svg("line",{x1:60,y1:60,x2:60,y2:420,stroke:"#9baabb"}));
    map.points.forEach((p,i)=>{
      const dominant=p.memberships.indexOf(Math.max(...p.memberships));
      const isSelected=!map.selectedPoints&&i===obs.mapPointIndex;
      const dot=svg("circle",{cx:X(p.x),cy:Y(p.y),r:isSelected?10:5,
        fill:isSelected?"#172d56":COLORS[dominant],opacity:isSelected?1:.52,
        stroke:isSelected?"#ffffff":"none","stroke-width":isSelected?3:0});
      dot.append(svg("title",{},isSelected?"Current session":"Other development observation"));
      chart.append(dot);
    });
    if(map.selectedPoints){
      const marker=svg("circle",{cx:X(current.x),cy:Y(current.y),r:13,fill:"#172d56",
        stroke:"#ffffff","stroke-width":4});
      marker.append(svg("title",{},"Current session"));
      chart.append(marker);
    }
    map.centres.forEach((p,i)=>{
      const centre = svg("g",{"data-centre":i,role:"button",tabindex:0,"aria-label":"Inspect cluster "+(i+1)});
      const select = () => document.getElementById("cd-memberships").children[i].click();
      centre.addEventListener("click",select);
      centre.addEventListener("keydown",e => {
        if (e.key==="Enter" || e.key===" ") { e.preventDefault(); select(); }
      });
      chart.append(centre);
      centre.append(svg("circle",{cx:X(p.x),cy:Y(p.y),r:14,fill:"#fff",stroke:COLORS[i],"stroke-width":3}),
        svg("text",{x:X(p.x),y:Y(p.y)+5,"text-anchor":"middle","font-weight":700,"font-size":15,fill:COLORS[i]},String(i+1)));
    });
    // PCA coordinates remain unchanged; axes are deliberately unlabelled for the viewer.
    // Their meaning and explained variance are retained in the thesis documentation.
    return chart;
  }
  function recordedRows(measurements,profiles=[]) {
    return measurements.map((value,i)=>{
      const row=html("tr");
      row.append(html("td",null,LABELS[i]),
        html("td",null,f(value)+" "+UNITS[i]));
      profiles.forEach(profile=>{
        row.append(html("td",null,f(profile.centre[i])+" "+UNITS[i]));
      });
      return row;
    });
  }
  function profileDetails(target,obs,profile,features,domain){
    target.replaceChildren();
    target.setAttribute("aria-label","Cluster "+profile.cluster+" recorded measurement comparison");
    const axis=html("div","cd-gap-axis");
    axis.setAttribute("aria-hidden","true");
    axis.append(...["Below centre","0","Above centre"].map(text=>html("span",null,text)));
    target.append(axis);
    for(let i=0;i<4;i++){
      const row=html("div","cd-feature");
      const difference=obs.measurements[i]-profile.centre[i];
      const gap=Math.abs(difference);
      const amount=gap<.001?"<0.001":f(gap);
      const direction=difference<0?" below":" above";
      row.append(html("span",null,LABELS[i]),html("strong","cd-feature-gap",
        difference===0?"At centre":amount+" "+UNITS[i]+direction));
      const track=html("div","cd-feature-track"),fill=html("span","cd-feature-fill");
      track.setAttribute("aria-hidden","true");
      fill.style[difference<0?"right":"left"]="50%";
      fill.style.width=(50*(gap/features[i].maximum)/domain)+"%";
      track.append(fill);row.append(track);target.append(row);
    }
  }
  function show(data,example,stage,method){
    const obs=data.cases.find(r=>r.example===example&&r.stage===stage);
    insist(obs,"observation not found");
    const which=obs[method];
    const fields=[
      ["Regression model predicted difficulty level",f(obs.originalPrediction)],
      ["Surrogate model predicted difficulty level",
        which.status==="OK"?f(which.prediction):"Unavailable"]
    ];
    if(method==="sugeno")fields.push(["Difference",which.status==="OK"?
      (which.prediction>=obs.originalPrediction?"+":"−")+
        f(Math.abs(which.prediction-obs.originalPrediction)):"—"]);
    const scores=document.getElementById("cd-"+method+"-scores");
    scores.replaceChildren(...fields.map(([name,value])=>{
      const card=html("div","cd-score");card.append(html("small",null,name),html("strong",null,value));return card;
    }));
    if(method==="mamdani"){
      document.getElementById("cd-tree").replaceChildren(treeChart(data.tree,obs));
      currentTreeZoom=1;
      zoomTree("reset");
      const recorded=document.getElementById("cd-recorded-rows");
      recorded.replaceChildren(...recordedRows(obs.measurements));
      document.getElementById("cd-rule-list").replaceChildren(...ruleList(obs));
      document.getElementById("cd-curve").replaceChildren(outputChart(obs));
      const diff=document.getElementById("cd-curve-difference");
      diff.textContent=obs.mamdani.status==="OK"?
        "Difference: "+(obs.mamdani.prediction>=obs.originalPrediction?"+":"−")+
        f(Math.abs(obs.mamdani.prediction-obs.originalPrediction)):"Difference unavailable";
    } else {
      document.getElementById("cd-sugeno-recorded-rows")
        .replaceChildren(...recordedRows(obs.measurements,data.profiles));
      document.getElementById("cd-scatter").replaceChildren(scatter(data.clusterMap,obs));
      const list=document.getElementById("cd-memberships"),detail=document.getElementById("cd-profile-detail");
      // One symmetric display domain for every case and cluster in this file.
      // The differences use the feature scaling already used in FCM inference.
      const largestGap=Math.max(.1,...data.cases.flatMap(({measurements})=>
        data.profiles.flatMap(({centre})=>measurements.map((value,i)=>
          Math.abs(value-centre[i])/data.features[i].maximum))));
      const domain=Math.ceil(largestGap*10)/10;
      const buttons=[],winner=obs.sugeno.memberships.indexOf(Math.max(...obs.sugeno.memberships));
      data.profiles.forEach((profile,i)=>{
        const b=html("button","cd-membership");b.type="button";
        b.setAttribute("aria-pressed",String(i===winner));
        const row=html("span","cd-membership-head");
        row.append(html("span",null,"Cluster "+(i+1)),
          html("strong",null,(100*obs.sugeno.memberships[i]).toFixed(1)+"%"));
        const track=html("span","cd-track"),fill=html("span","cd-fill");
        fill.style.width=(100*obs.sugeno.memberships[i])+"%";fill.style.background=COLORS[i];
        track.append(fill);b.append(row,track);
        b.addEventListener("click",()=>{
          buttons.forEach(btn=>btn.setAttribute("aria-pressed","false"));
          b.setAttribute("aria-pressed","true");profileDetails(detail,obs,profile,data.features,domain);
        });buttons.push(b);
      });
      list.replaceChildren(...buttons);profileDetails(detail,obs,data.profiles[winner],data.features,domain);
      const calcs=document.getElementById("cd-calculation");
      calcs.replaceChildren(...data.profiles.map((profile,i)=>{
        const r=html("div","cd-term");r.append(html("span",null,"Cluster "+(i+1)),
          html("strong",null,f(obs.sugeno.memberships[i])+" × "+f(profile.constant)+
          " = "+f(obs.sugeno.contributions[i])));return r;
      }),html("div","cd-total","Combined prediction = "+f(obs.sugeno.prediction)));
      const centres = document.querySelectorAll("#cd-scatter [data-centre]");
      const rows = document.querySelectorAll(".cd-cluster-recorded tr");
      let selected = winner;
      function highlight(index) {
        buttons.forEach((button,i) => {
          const match = i === index;
          centres[i].classList.toggle("linked",match);
          calcs.children[i].classList.toggle("linked",match);
          button.classList.toggle("linked",match);
          rows.forEach(row => row.children[i+2]?.classList.toggle("linked",match));
        });
      }
      buttons.forEach((button,i) => {
        button.addEventListener("click", () => { selected=i; highlight(i); });
        for (const el of [button,centres[i],calcs.children[i]]) {
          el.onpointerenter = () => highlight(i);
          el.onpointerleave = () => highlight(selected);
        }
      });
      highlight(selected);
    }
  }
  const API={validate,route,centroid,show,zoomTree,zoomStep,installTreeExplorer,plotBounds,
    linguisticLabel,outputChart,treeChart,activeTreeRoutes,outputCategories,
    recordedRows,wrappedFeatureName};
  if(typeof module!=="undefined"&&module.exports)module.exports=API;
  if(root)root.AuditoryCD=API;
})(typeof window!=="undefined"?window:null);

