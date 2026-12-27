'use strict';
const regularData=__MARKS__,extendedData=__EXT__,labelData=__LABEL_RESULTS__;
const mModels={large:"E5-large-instruct",base:"E5-base",kaz:"KazEmbed-V5",e5:"E5-small",qwen:"Qwen3-Embedding 0.6B",bge:"BGE-reranker-v2-m3"};
const mColumns=[[0,3],[2,1],[4,7],[6,5]];
const mLanguages=["Қайдан / Қайда","Откуда / Куда","From / To","Жөнелу қаласы / Келу қаласы"];
let marks=extendedData,mMode="colon",mGoalFirst=false,mDirection=0,mMask=12,mLang=0;

function mTrial(model,pair,frame,mask,dir,reverse,goal=mGoalFirst,language=mLang){
    const v=mMode==="roles"?labelData.scores[model][pair][language]:marks.scores[model][pair][mask];
    const cols=mColumns[frame],index=(goal?2:0)+dir;
    const direct=cols.map(i=>v[index][i]),other=cols.map(i=>v[index^1][i]);
    const signed=direct.map((s,i)=>s-other[i]),values=reverse?signed:direct;
    const gap=values[0]-values[1];
    const chosen=Math.abs(gap)<=1e-9?2:Number(gap<0);
    return {direct,other,signed,values,chosen,points:chosen===2?0.5:Number(chosen===dir)};
}
function mTotal(model,mask,reverse,goal=mGoalFirst,language=mLang){
    let hits=0,total=0;
    for(let pair=0;pair<marks.cities.length;pair++)for(let frame=0;frame<4;frame++)for(let direction=0;direction<(reverse?1:2);direction++){
        hits+=mTrial(model,pair,frame,mask,direction,reverse,goal,language).points;
        total++;
    }
    return [hits,total];
}
function mChanges(model,reverse){
    let punctuation=0,role=0,total=0;
    for(let k=0;k<marks.cities.length;k++)for(let i=0;i<4;i++)for(let dr=0;dr<(reverse?1:2);dr++){
        const choices=[false,true].flatMap(goal=>[12,6].map(mask=>mTrial(model,k,i,mask,goal?1-dr:dr,reverse,goal).chosen));
        const flipped=(a,b)=>Number(choices[a]!==2&&choices[b]!==2&&choices[a]!==choices[b]);
        punctuation+=flipped(0,1)+flipped(2,3);
        role+=flipped(0,2)+flipped(1,3);
        total+=2;
    }
    return [punctuation,role,total];
}
function mSetup(mode){
    mMode=mode;
    const roles=mode==="roles",single=mode==="colon";
    marks=mode==="all"?regularData:extendedData;
    mMask=single?12:15;
    mDirection=0;mGoalFirst=false;mLang=0;
    fc('mpair').replaceChildren();fc('mmodel').replaceChildren();
    fc('mframe').value="0";fc('mway').value="reverse";
    for(const [id,value] of [["minside","all"],["moutside","colon"],["mroles","roles"]]){
        fc(id).setAttribute("aria-pressed",value===mode);
    }
    fc("mbits").hidden=mode!=="all";
    fc("mmove").hidden=roles;
    fc("mchoices").hidden=!roles;
    fc("mnote2").hidden=mode==="all";
    fc("mhead").textContent=single?"Что сильнее — буква или двоеточие?":roles?"Если сначала указать, куда едешь":"Убери знаки. Куда едет пассажир?";
    fc("mlead").textContent=single?
        "Перенеси двоеточие между полями. Маршрут прежний. Теперь перенеси букву «н» между «Қайдан» и «Қайда». Направление меняется. Посмотри, когда поиск выберет другой текст.":
        roles?"Оставь города на своих местах и поменяй подписи «откуда» и «куда» местами. Затем сравни языки подписей. Оба сообщения и названия городов остаются на казахском.":
        "В двух текстах отличается только место конечной «н». Включай и убирай точки и двоеточия в запросе. Правильный маршрут остаётся прежним.";
    fc("mtoggle").parentNode.classList.toggle("isRoles",roles);
    fc("mcomptitle").textContent=roles?"Как влияют язык и порядок полей":"Одинаковые запросы для шести моделей";
    fc("mfirstcol").textContent=roles?"Метки":"Модель";
    marks.cities.forEach((xs,i)=>fc("mpair").append(new Option(xs.join(" · "),i)));
    for(const id of roles?["bge","large"]:Object.keys(mModels)){
        fc("mmodel").append(new Option(mModels[id],id));
    }
    const example=marks.cities.findIndex((_,k)=>{
        const choice=(mask,goal,language=0)=>mTrial(roles?"bge":"large",k,0,mask,goal?1:0,true,goal,language).chosen;
        if(roles)return choice(15,false)===0&&choice(15,true)===0&&choice(15,true,2)===1;
        if(single)return [false,true].every(goal=>choice(12,goal)===1&&choice(6,goal)===0);
        return choice(15,false)===0&&choice(0,false)===1;
    });
    fc("mpair").value=String(Math.max(0,example));
}
function redrawMarks(){
    const k=Number(fc("mpair").value),model=fc("mmodel").value,frame=Number(fc("mframe").value),reverse=fc("mway").value==="reverse";
    const single=mMode==="colon",roles=mMode==="roles",a=marks.cities[k],dr=mDirection;
    const route=i=>a[i]+" → "+a[1-i];
    const active=i=>Boolean(mMask&(8>>i));
    const sign=i=>":.:."[i];
    const labels=labelData.labels[mLang];
    const pos=mGoalFirst?1:0;
    function query(i,html=false){
        const words=[labels[pos],a[i^pos],labels[1-pos],a[(1-i)^pos]];
        return words.map((w,j)=>{
            const t=html&&j%2===0&&w==="Қайдан"?'Қайда<span class="nrole">н</span>':w;
            return t+(active(j)?(html?"<mark>"+sign(j)+"</mark>":sign(j)):"");
        }).join(" ");
    }
    fc("mreq").textContent="Нужен маршрут   "+route(dr);
    fc("mquery").innerHTML=query(dr,true);
    fc("mtoggle").textContent=single?"Перенести двоеточие":roles?(mLang===0?"Перенести «н»":"Поменять подписи местами"):mMask===0?"Вернуть все знаки":"Убрать все знаки";
    fc("mmove").textContent=single?"Перенести «н»":mMask===12||mMask===6?"Перенести двоеточие":"Оставить одно «:»";
    fc("mnote2").textContent=roles?(mGoalFirst?"Первым указан пункт прибытия.":"Первым указан пункт отправления."):"Қайдан — откуда. Қайда — куда.";
    for(const b of document.querySelectorAll("[data-lang]"))b.setAttribute("aria-pressed",Number(b.dataset.lang)===mLang);
    const words=["Қайдан:",a[dr]+".","Қайда:",a[1-dr]+"."];
    for(const b of document.querySelectorAll("[data-bit]")){
        const j=Number(b.dataset.bit);
        b.textContent=words[j];b.setAttribute("aria-pressed",active(j));
        b.setAttribute("aria-label",(active(j)?"Убрать":"Добавить")+(j%2?" точку":" двоеточие")+" после "+words[j].slice(0,-1));
    }
    const r=mTrial(model,k,frame,mMask,dr,reverse);
    fc("mcards").innerHTML=mColumns[frame].map((j,i)=>{
        const marker=i===dr?'<span class="check">✓ Верный маршрут</span>':'<span class="caption">Обратный маршрут</span>';
        const vote=i===r.chosen?'<strong class="'+(i===dr?"ok":"err")+'">Выбор модели</strong>':"";
        const doc=marks.texts[k][j].replace("қаласынан","қаласына<mark>н</mark>");
        return '<article class="'+(i===dr?"correct":"")+'"><div class="flex"><span class="eyebrow">Текст '+(i+1)+'</span>'+marker+'</div><p class="sentence" lang="kk">'+doc+'</p><div class="route"><span>'+route(i)+'</span>'+vote+'<span class="mini">'+fmt(r.values[i])+'</span></div></article>';
    }).join("");
    fc("mverdict").className=r.chosen===2?"":r.chosen===dr?"ok":"err";
    fc("mverdict").textContent=r.chosen===2?"Одинаковые оценки":r.chosen===dr?"Верно · "+route(dr):"Ошибка · "+route(1-dr);
    const [hits,total]=mTotal(model,mMask,reverse);
    fc("mstat").textContent=mModels[model]+" · "+String(hits).replace(".",",")+" из "+total+" · "+percent(hits/total);
    fc("mnote").textContent=reverse?"Из балла каждого текста вычитаем его балл для встречного запроса «"+query(1-dr)+"». Выигрывает бо́льшая разность.":"Берём баллы только по текущему запросу. Выигрывает текст с большей оценкой.";
    fc("mraw").innerHTML=[[query(dr),r.direct],[query(1-dr),r.other],["Разность",r.signed]].map(([label,v],i)=>'<tr class="'+(i===(reverse?2:0)?"active":"")+'"><td>'+label+'</td><td>'+fmt(v[0])+'</td><td>'+fmt(v[1])+'</td></tr>').join("");
    fc("mcount").textContent=marks.cities.length+" пары названий, две фразы, два порядка имён. "+(reverse?"С обратным запросом результат зеркальный. Считаем каждую пару текстов один раз.":"С одним запросом учитываем оба направления.")+" Всего "+total+" сравнений.";
    fc("mleft").textContent=roles?"Сначала откуда":single?"После «"+labels[pos]+"»":"Со знаками";
    fc("mright").textContent=roles?"Сначала куда":single?"После «"+labels[1-pos]+"»":"Без знаков";
    const cell=([h,n])=>'<td>'+percent(h/n)+'<small>'+String(h).replace(".",",")+' / '+n+'</small></td>';
    if(roles){
        fc("mtable").innerHTML=mLanguages.map((name,i)=>'<tr class="'+(mLang===i?'active':'')+'"><td>'+name+'</td>'+[false,true,mGoalFirst].map(first=>cell(mTotal(model,15,reverse,first,i))).join("")+"</tr>").join("");
    }else{
        fc("mtable").innerHTML=Object.entries(mModels).map(([id,name])=>'<tr class="'+(model===id?'active':'')+'"><td>'+name+'</td>'+(single?[12,6,mMask]:[15,0,mMask]).map(mask=>cell(mTotal(id,mask,reverse))).join("")+"</tr>").join("");
    }
    fc("mmarker").hidden=!single;
    if(single){
        const [pun,letter,count]=mChanges(model,reverse);
        fc("mmarker").textContent="При сравнении четырёх записей "+mModels[model]+" меняет выбор в "+percent(pun/count)+" случаев при переносе двоеточия и в "+percent(letter/count)+" при переносе «н». Переходов каждого вида — "+count+". Ничью не считаем сменой ответа.";
    }
}
function marksSection(){
    for(const id of ["ticketLab","initialLab","formatLab"])fc(id).hidden=true;
    for(const id of ["toFirst","toTicket","toLab"])fc(id).setAttribute("aria-pressed","false");
    fc("toMarks").setAttribute("aria-pressed","true");
    fc("marksLab").hidden=false;
    document.querySelector("header .tag").textContent="Казахский поиск · опыт 01";
    redrawMarks();
}
function swapLabels(){mGoalFirst=!mGoalFirst;mDirection^=1}
mSetup(location.hash==="#all"?"all":location.hash==="#roles"?"roles":"colon");
for(const [id,value] of [["minside","all"],["moutside","colon"],["mroles","roles"]])fc(id).onclick=()=>{mSetup(value);redrawMarks()};
for(const id of ["mpair","mmodel","mframe","mway"])fc(id).onchange=redrawMarks;
for(const b of document.querySelectorAll("[data-bit]"))b.onclick=()=>{mMask^=8>>Number(b.dataset.bit);redrawMarks()};
for(const b of document.querySelectorAll("[data-lang]"))b.onclick=()=>{mLang=Number(b.dataset.lang);redrawMarks()};
fc("mtoggle").onclick=()=>{
    if(mMode==="roles")swapLabels();
    else mMask=mMode==="colon"?(mMask===12?6:12):(mMask===0?15:0);
    redrawMarks();
};
fc("mmove").onclick=()=>{
    if(mMode==="colon")swapLabels();
    else mMask=mMask===12?6:12;
    redrawMarks();
};
fc("mdir").onclick=()=>{mDirection^=1;redrawMarks()};
fc("toMarks").onclick=marksSection;
if(!["#form","#ticket","#route"].includes(location.hash))marksSection();
