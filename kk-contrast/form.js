'use strict';
const pairs32 = __NEW_NAMES__;
let formMode=0;
const modes=["Вопрос","Поля без знаков","Поля со знаками"];
const fc=id=>document.getElementById(id);
function norm(text,mode){
    let t=text.toLowerCase();
    return mode===2?t:(t.match(/\p{L}+(?:-\p{L}+)*/gu)||[]).join(" ");
}
function bag(s,mode){
    let chars=Array.from(norm(s,mode)), v=new Map(), size=0;
    for(let w=3;w<=5;w++) for(let i=0;i+w<=chars.length;i++){
        let k=chars.slice(i,i+w).join(""),old=v.get(k)||0;
        v.set(k,old+1);
        size+=2*old+1;
    }
    return {v,size};
}
function sim(a,b){
    let t=0;
    for(const [k,v] of a.v) t+=v*(b.v.get(k)||0);
    return t/Math.sqrt(a.size*b.size);
}
function askLab(a,b,mode){
    return mode===0?a+" қаласынан "+b+" қаласына қалай жетуге болады?":"Қайдан: "+a+". Қайда: "+b+".";
}
function trialLab(a,b,mode,frame,order){
    const route=(x,y)=>[x+" қаласынан",y+" қаласына"];
    const doc=(x,y,sw)=>{const z=route(x,y);if(sw)z.reverse();return (frame?"Ол ":"Жолаушы ")+z.join(" ")+(frame?" жолға шықты.":" келді.")};
    const ds=[doc(a,b,order),doc(b,a,!order)];
    const q=askLab(a,b,mode);
    const q1=bag(q,mode),q2=bag(askLab(b,a,mode),mode);
    const scored=ds.map(s=>{const d=bag(s,mode);const f=sim(q1,d),r=sim(q2,d);return [f,r,f-r]});
    const gap=scored[0][2]-scored[1][2];
    return {q,ds,scored,winner:Math.abs(gap)<1e-9?2:gap>0?0:1};
}
function updateLab(){
    const a=fc('fromCity').value.trim(),b=fc('toCity').value.trim();
    const valid=a.toLowerCase()!==b.toLowerCase()&&[a,b].every(txt=>/^\p{L}+(?:-\p{L}+)*$/u.test(txt));
    fc("badCity").hidden=valid;fc("labContent").hidden=!valid;
    if(!valid)return;
    const {q,ds,scored,winner}=trialLab(a,b,formMode,0,0);
    fc("formSource").textContent=formMode===1?q:"Запрос · "+a+" → "+b;
    fc("formQuestion").textContent=formMode===1?q.replace(/[:.]/g,""):q;
    fc("labCards").innerHTML=[0,1].map(i=>'<article class="'+(i?'':'correct')+'"><div class="flex"><span class="eyebrow">Текст '+(i+1)+'</span><span class="check '+(i?'err':'')+'">'+(i===winner?'Выбор поиска':'')+'</span></div><p lang="kk" class="sentence">'+ds[i].replace('қаласынан','қаласына<mark>н</mark>')+'</p><p class="route">'+(i?b+" → "+a:a+" → "+b)+'</p></article>').join("");
    const s=winner===2?'Ничья.':winner?'Направление перепутано.':'Направление верное.';
    let why="Оценки видны в таблице.";
    if(formMode===0)why='В вопросе «н» перед названием пункта прибытия. Точно так же начинается совпадение в первом тексте.';
    if(formMode===1)why='После удаления двоеточия «н» в слове «Қайдан» оказывается перед пунктом отправления. Подсказка указывает в другую сторону.';
    if(formMode===2)why='Двоеточие отделяет последнюю букву «Қайдан» от пробела. Привычная подсказка исчезает.';
    const cap=s=>Array.from(s.toLowerCase()).slice(0,3).join("");
    if(formMode!==2 && cap(a)===cap(b))why='У названий одно начало. В пяти символах «н '+cap(a)+'» различия ещё нет. Остальные совпадения и длины векторов тоже влияют на результат.';
    if(formMode===1 && a.toLowerCase()==="қазан" && b.toLowerCase()==="қарағанды")why='Это исключение. После очистки окончание самого названия «Қазан» соединяется с «Қайда». Совпадения «ан қа» и «н қа» усиливают первый текст.';
    fc('reversal').innerHTML='<strong class="'+(winner===0?'ok':winner===1?'err':'')+'">'+s+'</strong> '+why;
    fc('calc').innerHTML=scored.map((v,i)=>'<tr class="'+(i===winner?'active':'')+'"><td>Текст '+(i+1)+'</td>'+v.map(x=>'<td>'+x.toFixed(5).replace('.',',').replace('-','−')+'</td>').join('')+'</tr>').join('');
}
function selectLab(mode){
    formMode=mode;
    document.querySelectorAll("[data-format]").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.format)===mode));
    updateLab();
}
function replayLab(){
    const counts=modes.map((_,i)=>[0,0,0]);
    for(const [a,b] of pairs32)for(let f=0;f<2;f++)for(let order=0;order<2;order++)for(let dir=0;dir<2;dir++){
        const start=dir?b:a,end=dir?a:b;
        for(let mode=0;mode<3;mode++){
            const r=trialLab(start,end,mode,f,order);
            counts[mode][r.winner]++;
        }
    }
    fc("trialResults").innerHTML=counts.map((v,i)=>'<tr><td>'+modes[i]+'</td>'+v.map(n=>'<td>'+n+'</td>').join('')+'</tr>').join('');
    fc("labStats").hidden=false;
    fc("labStatus").textContent="Все 768 сравнений пересчитаны в браузере без обращения к серверу.";
    return counts;
}
function sectionToggle(second){
    fc("marksLab").hidden=true;fc("toMarks").setAttribute("aria-pressed","false");
    fc("ticketLab").hidden=true;fc("toTicket").setAttribute("aria-pressed","false");
    fc("initialLab").hidden=second;fc("formatLab").hidden=!second;
    fc("toFirst").setAttribute("aria-pressed",!second);
    fc("toLab").setAttribute("aria-pressed",second);
    document.querySelector("header .tag").textContent="Казахский поиск · опыт "+(second?"03":"02");
    if(second)updateLab();
}
fc("toFirst").onclick=()=>sectionToggle(false);
fc("toLab").onclick=()=>sectionToggle(true);
for(const b of document.querySelectorAll("[data-format]"))b.onclick=()=>selectLab(Number(b.dataset.format));
for(const id of ["fromCity","toCity"])fc(id).addEventListener("input",updateLab);
fc("flipCities").onclick=()=>{
    const x=fc('fromCity'),y=fc('toCity');
    [x.value,y.value]=[y.value,x.value];updateLab();
};
fc("recheck").onclick=()=>{
    fc("recheck").disabled=true;
    fc("labStatus").textContent='Вычисляем совпадения…';
    setTimeout(()=>{try{replayLab()}finally{fc("recheck").disabled=false}},20);
};
for(const btn of document.querySelectorAll("[data-cities]"))btn.onclick=()=>{
    [fc("fromCity").value,fc("toCity").value]=btn.dataset.cities.split("|");
    selectLab(1);
};
sectionToggle(location.hash==="#form");
