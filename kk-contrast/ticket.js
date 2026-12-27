'use strict';
const ticketData=__TICKET_DATA__;
const ttModels=["e5","large","qwen","bge"];
let tDir=1;
pairs32.forEach(([a,b],i)=>fc("ticketPair").append(new Option(a+' · '+b,i)));
ttModels.forEach(m=>fc("ticketModel").append(new Option(names[m],m)));
fc("ticketModel").value="large";
fc("ticketPair").value="21";
function ticketResults(pair,shape,order,model,dr){
    const scores=ticketData.models[model][pair],of=shape==="near"?0:4;
    const hit=order?[2,1]:[0,3];
    const whole=hit.map(j=>scores.w[dr][of+j]);
    const signed=hit.map(j=>scores.w[dr][of+j]-scores.w[1-dr][of+j]);
    const lines=hit.map(j=>{
        // The ticket generator orders each city's two literal fields as source then goal.
        const ia=of+(j%2),ib=of+3-(j%2);
        const t=scores.l;
        return (t[dr][ia]+t[3-dr][ib]-t[1-dr][ia]-t[2+dr][ib])/2;
    });
    return [whole,signed,lines];
}
function drawTicket(){
    const id=Number(fc("ticketPair").value),shape=fc("ticketShape").value,o=Number(fc("ticketOrder").value),model=fc("ticketModel").value;
    const pair=pairs32[id];
    const title=i=>pair[i]+" → "+pair[1-i];
    fc("ticketLabel").textContent="Запрос · "+title(tDir);
    fc("ticketQuestion").textContent=pair[tDir]+" қаласынан "+pair[1-tDir]+" қаласына қалай жетуге болады?";
    const cards=[0,1].map(i=>{
        const field=j=>{
            const phrase=pair[j]+(shape==="far"?" қаласының орталық теміржол вокзалына":" қаласына");
            const note=(shape==="near"?"орталық теміржол вокзалы, ":"")+"жолаушылар залы тәулік бойы ашық";
            return '<div class="ticketRow" lang="kk">'+phrase+(i===j?"<mark>н</mark>":"")+' <span>('+note+')</span></div>';
        };
        return '<article class="'+(i===tDir?'correct':'')+'"><div class="flex"><span class="eyebrow">Билет '+(i+1)+'</span><span class="check">'+(i===tDir?'✓ Верный':'')+'</span></div><div class="tTitle" lang="kk">Пойыз билеті</div>'+field(o)+field(1-o)+'<p class="route">'+title(i)+'</p></article>';
    });
    fc("ticketCards").innerHTML=cards.join('');
    const results=ticketResults(id,shape,o,model,tDir);
    fc("ticketScores").innerHTML=results.map((v,i)=>{
        const chosen=Math.abs(v[0]-v[1])<1e-9?-1:Number(v[1]>v[0]);
        return '<div class="out"><div class="caption">'+['Целиком','С вычитанием','По строкам'][i]+'</div><div class="answer '+(chosen<0?'':chosen===tDir?'ok':'err')+'">'+(chosen<0?'Ничья':'Билет '+(chosen+1)+' · '+(chosen===tDir?'верно':'ошибка'))+'</div><div class="mini">'+fmt(v[0])+' / '+fmt(v[1])+'</div></div>'
    }).join('');
    fc('ticketSummary').innerHTML=[...ttModels.slice(0,3),'dense','bge'].map(m=>'<tr class="'+(m===model?'active':'')+'"><td>'+names[m]+'</td>'+ticketData.totals[m][shape].map(v=>'<td>'+percent(v)+'</td>').join('')+'</tr>').join('');
    fc("ticketExplanation").textContent=shape==="far"?"Окончание на слове «вокзал». С вопросом о городе в каждой паре четыре модели сохраняли свой выбор при смене направления. У BGE вопрос о вокзале дал 127 верных ответов из 128.":"Окончание ближе к названию города. У модели BGE изменился результат. У остальных сравни первые две колонки.";
}
function ticketSection(){
    sectionToggle(false);fc("initialLab").hidden=true;fc("ticketLab").hidden=false;
    fc("toFirst").setAttribute("aria-pressed","false");fc("toTicket").setAttribute("aria-pressed","true");
    document.querySelector("header .tag").textContent="Казахский поиск · опыт 04";
    drawTicket();
}
fc("ticketSwap").onclick=()=>{tDir^=1;drawTicket()};
for(const id of ["ticketPair","ticketModel","ticketShape","ticketOrder"])fc(id).onchange=drawTicket;
fc("toTicket").onclick=ticketSection;
if(location.hash==="#ticket")ticketSection();
