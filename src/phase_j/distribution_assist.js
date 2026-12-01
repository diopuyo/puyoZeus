/* OBS には、詳しい復旧手順の代わりに短い状態だけを表示する。 */
(() => {
  const line = document.createElement('div');
  line.id = 'input-assist-line';
  Object.assign(line.style, {position:'absolute',top:'50%',left:'50%',transform:'translate(-50%,-50%)',whiteSpace:'nowrap',zIndex:'100',
    background:'#252834',color:'white',borderLeft:'4px solid #ffcd68',borderRadius:'6px',
    padding:'6px 12px',font:'600 18px system-ui'});
  line.hidden = true;
  document.getElementById('panel').append(line);
  const style=document.createElement('style');
  style.textContent='#panel:has(#input-assist-line:not([hidden])) .meta{visibility:hidden}';
  document.head.append(style);
  async function refresh() {
    try {
      const response = await fetch('/api/input-health',{cache:'no-store'});
      if (!response.ok) throw Error();
      const view = await response.json();
      line.textContent = view.headline?.[document.documentElement.lang==='en'?1:0] || '';
      line.hidden = !line.textContent;
    } catch { line.hidden = true; }
    setTimeout(refresh,2000);
  }
  refresh();
})();
