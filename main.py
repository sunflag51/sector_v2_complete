from __future__ import annotations

import re
import unicodedata
from io import BytesIO
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

VERSION = '2.0.0'
US = {'XLB':'素材','XLC':'通信サービス','XLE':'エネルギー','XLF':'金融',
      'XLI':'資本財','XLK':'情報技術','XLP':'生活必需品','XLRE':'不動産',
      'XLU':'公益事業','XLV':'ヘルスケア','XLY':'一般消費財'}
JP = {f'{1617+i}.T': name for i,name in enumerate([
    '食品','エネルギー資源','建設・資材','素材・化学','医薬品','自動車・輸送機',
    '鉄鋼・非鉄','機械','電機・精密','情報通信・サービスその他','電力・ガス',
    '運輸・物流','商社・卸売','小売','銀行','金融（除く銀行）','不動産'])}
CONFIG = {'日本株': (JP,'1306.T','TOPIX連動ETF（1306）','JPX','Asia/Tokyo','円'),
          '米国株': (US,'SPY','S&P 500連動ETF（SPY）','NYSE','America/New_York','ドル')}
COLS = ['Open','High','Low','Close','Volume']
DAILY = ['20日RSがプラス','20日RSが5日前より改善','終値が20日線以上','終値が50日線以上']
WEEKLY = ['確定週終値が30週線より上','30週線が4週前より上','直前12週高値を上抜け',
          '確定週終値が週足の雲より上','週出来高が直前10週平均の1.5倍以上']
PREFERRED = ['改善初期候補','第2ステージ初期・週足確認']
JPX_PAGE = 'https://www.jpx.co.jp/markets/statistics-equities/misc/01.html'


def finite(x):
    try: return bool(np.isfinite(float(x)))
    except (TypeError, ValueError): return False


def fmt(x, digits=2, suffix='', signed=False):
    return (f'{float(x):+,.{digits}f}' if signed else f'{float(x):,.{digits}f}')+suffix if finite(x) else 'データ不足'


def last(s):
    # Never silently reuse an old value when the current value is missing.
    return float(s.iloc[-1]) if len(s) and finite(s.iloc[-1]) else np.nan


def ret(s, n):
    a=s.iloc[-n-1:]
    if len(a)!=n+1 or a.isna().any() or not finite(a.iloc[0]) or a.iloc[0]<=0: return np.nan
    return float((a.iloc[-1]/a.iloc[0]-1)*100)


def normalize_ticker(value, market):
    t=unicodedata.normalize('NFKC',str(value)).strip().upper()
    if market=='日本株':
        t=t.removesuffix('.T')
        return t+'.T' if re.fullmatch(r'[0-9A-Z]{4}',t) and t[0].isdigit() else None
    return t.replace('.','-') if re.fullmatch(r'[A-Z][A-Z0-9-]*(?:\.[A-Z])?',t) and not t.endswith('.T') else None


@st.cache_data(ttl=900, show_spinner=False)
def market_schedule(calendar, timezone, today):
    end=pd.Timestamp(today)+pd.Timedelta(days=7)
    start=pd.Timestamp(today)-pd.DateOffset(years=5)-pd.Timedelta(days=14)
    cal=mcal.get_calendar(calendar)
    schedule=cal.schedule(start_date=start.date(), end_date=end.date())
    schedule.index=pd.DatetimeIndex(schedule.index).tz_localize(None).normalize()
    # Conservative buffer after exchange close for the data provider.
    if calendar=='JPX':
        current=schedule.index>=pd.Timestamp('2024-11-05')
        official=(schedule.index[current]+pd.Timedelta(hours=15,minutes=30)).tz_localize(timezone).tz_convert('UTC')
        schedule.loc[current,'market_close']=official
    return schedule


def clean_frame(frame, ticker):
    if frame is None or frame.empty: raise ValueError('価格データが空です')
    if isinstance(frame.columns,pd.MultiIndex):
        for level in range(frame.columns.nlevels):
            if ticker in frame.columns.get_level_values(level):
                frame=frame.xs(ticker,axis=1,level=level); break
        else: raise ValueError('銘柄列なし')
    if not set(COLS[:4]).issubset(frame.columns): raise ValueError('価格列が不足')
    x=frame.reindex(columns=COLS).apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    x.index=pd.DatetimeIndex(x.index).tz_localize(None).normalize()
    x=x.sort_index(); x=x.loc[~x.index.duplicated(keep='last')]
    x=x.loc[(x[COLS[:4]]>0).all(axis=1)]
    x['Volume']=x.Volume.where(x.Volume>=0)
    if x.empty: raise ValueError('有効な価格なし')
    return x


@st.cache_data(ttl=1800,show_spinner=False)
def download_prices(tickers, cutoff):
    data={}; errors={}
    for offset in range(0,len(tickers),25):
        batch=list(tickers[offset:offset+25]); raw=None
        try:
            raw=yf.download(batch,period='5y',interval='1d',auto_adjust=True,
                            group_by='ticker',progress=False,threads=4,timeout=20)
        except Exception: pass
        for t in batch:
            try:
                if len(batch)>1 and raw is not None and not isinstance(raw.columns,pd.MultiIndex):
                    raise ValueError('一括取得の銘柄別列が不足')
                x=clean_frame(raw,t).loc[:cutoff]
                if x.empty: raise ValueError('確定足なし')
            except Exception:
                try:
                    x=clean_frame(yf.Ticker(t).history(period='5y',interval='1d',auto_adjust=True,timeout=20),t).loc[:cutoff]
                    if x.empty: raise ValueError('確定足なし')
                except Exception as e: errors[t]=str(e); continue
            data[t]=x
    return data,errors


def align(raw,sessions):
    if raw is None or raw.empty: return pd.DataFrame(columns=COLS,index=pd.DatetimeIndex([]),dtype=float)
    return raw.reindex(sessions[sessions>=raw.index[0]])


def indicators(df):
    x=df.copy(); c,h,l,v=x.Close,x.High,x.Low,x.Volume
    for n in (20,50,200): x[f'MA{n}']=c.rolling(n).mean()
    prev=c.shift(1)
    tr=pd.concat([h-l,(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1).where(c.notna())
    x['ATR14']=tr.rolling(14).mean()
    span=h-l
    clv=((2*c-h-l)/span.replace(0,np.nan)).clip(-1,1).where(span!=0,0).where(c.notna())
    vol=v.where(c.notna()); avg=vol.rolling(20).mean().replace(0,np.nan)
    direction=np.sign(c.diff()); signed=direction*vol; pressure=clv*vol
    x['CMF20']=pressure.rolling(20).sum()/vol.rolling(20).sum().replace(0,np.nan)
    x['OBV']=signed.fillna(0).cumsum().where(signed.notna())
    x['ADL']=pressure.fillna(0).cumsum().where(pressure.notna())
    x['OBV20_change']=signed.rolling(20).sum()/avg
    x['ADL20_change']=pressure.rolling(20).sum()/avg
    mid=lambda n:(h.rolling(n).max()+l.rolling(n).min())/2
    x['雲A']=((mid(9)+mid(26))/2).shift(26); x['雲B']=mid(52).shift(26)
    x['雲上']=x[['雲A','雲B']].max(axis=1,skipna=False); x['雲下']=x[['雲A','雲B']].min(axis=1,skipna=False)
    return x


def weekly_bars(df,schedule,asof):
    if df.empty: return pd.DataFrame(columns=COLS,index=pd.DatetimeIndex([]),dtype=float)
    # Weekly index uses the real last scheduled session, not an artificial Friday.
    weeks=pd.Series(schedule.index,index=schedule.index).groupby(schedule.index.to_period('W-FRI'))
    records=[]; dates=[]
    for _,group in weeks:
        days=pd.DatetimeIndex(group.values); end=days[-1]
        if end>asof or days[0]<df.index[0]: continue
        x=df.reindex(days)
        if x[COLS[:4]].isna().any().any(): row={c:np.nan for c in COLS}
        else: row={'Open':x.Open.iloc[0],'High':x.High.max(),'Low':x.Low.min(),'Close':x.Close.iloc[-1],
                   'Volume':x.Volume.sum(min_count=len(days))}
        dates.append(end); records.append(row)
    return pd.DataFrame(records,index=pd.DatetimeIndex(dates),columns=COLS,dtype=float)


def compare(a,b,op='>'):
    if not (finite(a) and finite(b)): return None
    return bool(a>=b if op=='>=' else a>b)


def cloud_label(c,top,bottom):
    if not all(map(finite,[c,top,bottom])): return 'データ不足'
    return '雲の上' if c>top else '雲の下' if c<bottom else '雲の中'


def evaluate(raw,market_df,schedule,asof,sector_df=None):
    x=indicators(raw); w=weekly_bars(raw,schedule,asof); wi=indicators(w)
    ratio=x.Close/market_df.Close.reindex(x.index)
    rs5,rs20,rs60=[ret(ratio,n) for n in (5,20,60)]
    accel=rs20-ret(ratio.iloc[:-5],20)
    c,ma20,ma50,atr=map(last,[x.Close,x.MA20,x.MA50,x.ATR14])
    top,bottom=last(x['雲上']),last(x['雲下']); cloud=cloud_label(c,top,bottom)
    distance=(top-c)/atr if cloud=='雲の下' and finite(atr) and atr>0 else (0.0 if cloud=='雲の中' else ((c-top)/atr if cloud=='雲の上' and finite(atr) and atr>0 else np.nan))
    wc=last(w.Close); wma=w.Close.rolling(30).mean(); wm=last(wma); wd=last(wma.diff(4)); wh=last(w.High.shift(1).rolling(12).max())
    wt,wb=last(wi['雲上']),last(wi['雲下']); prior=last(w.Volume.shift(1).rolling(10).mean()); wv=last(w.Volume)
    vr=wv/prior if finite(prior) and prior>0 and finite(wv) else np.nan
    dc=[(rs20,0,'>'),(accel,0,'>'),(c,ma20,'>='),(c,ma50,'>=')]
    wc_pairs=[(wc,wm,'>'),(wd,0,'>'),(wc,wh,'>'),(wc,wt,'>'),(vr,1.5,'>=')]
    checks=[compare(*a) for a in dc]; week_checks=[compare(*a) for a in wc_pairs]
    stage=all(q is True for q in week_checks)
    n=sum(q is True for q in checks); sn=sum(q is True for q in week_checks)
    r20=ret(x.Close,20); mr20=ret(market_df.Close.reindex(x.index),20)
    rs_sector=ret(x.Close/sector_df.Close.reindex(x.index),20) if sector_df is not None else np.nan
    valid_dates=x.Close.dropna().index
    data_date=str(valid_dates[-1].date()) if len(valid_dates) else 'なし'
    # Insufficient or stale prices never qualify for a ranking or a signal.
    enough=len(x)>=210 and x.Close.iloc[-210:].notna().all() and market_df.Close.reindex(x.index).iloc[-210:].notna().all()
    if sector_df is not None: enough=enough and sector_df.Close.reindex(x.index).iloc[-210:].notna().all()
    if not enough: state='データ不足・比較対象外'
    elif sector_df is not None:
        if stage and cloud=='雲の上': state='第2ステージ初期・確認候補'
        elif rs_sector>0 and rs20>0 and c>=ma20: state='個別株の改善初期'
        elif rs_sector>0: state='セクター内で相対的に強い'
        else: state='候補条件不足'
    elif stage: state='第2ステージ初期・週足確認'
    elif n>=3: state='改善初期候補'
    elif r20>mr20: state='市場より底堅い・上昇未確認'
    else: state='改善条件不足'
    row={'状態':state,'成立数':f'{n}/4（不足{checks.count(None)}）','週足成立数':f'{sn}/5（不足{week_checks.count(None)}）',
         '5日RS(%)':rs5 if enough else np.nan,'20日RS(%)':rs20 if enough else np.nan,'60日RS(%)':rs60 if enough else np.nan,
         '20日RSの5日改善(ポイント)':accel if enough else np.nan,'20日株価(%)':r20,'市場20日(%)':mr20,
         '市場との差(ポイント)':r20-mr20,'終値':c,'20日線':ma20,'50日線':ma50,'200日線':last(x.MA200),
         '週終値':wc,'30週線':wm,'30週線4週変化':wd,'上抜け基準':wh,'週出来高比':vr,
         '週足雲上限':wt,'週足雲下限':wb,'週足雲':cloud_label(wc,wt,wb),'日足雲状況':cloud,'雲までATR':distance,
         'CMF20':last(x.CMF20),'CMF20の5日変化':last(x.CMF20.diff(5)),
         'OBV20変化':last(x.OBV20_change),'OBV20の5日変化':last(x.OBV20_change.diff(5)),
         'A/D20変化':last(x.ADL20_change),'A/D20の5日変化':last(x.ADL20_change.diff(5)),
         '252日高値から(%)':last((x.Close/x.Close.rolling(252).max()-1)*100),
         '20日平均売買代金（概算）':last((x.Close*x.Volume).rolling(20).mean()),
         '20日対セクターRS(%)':rs_sector if enough else np.nan,'データ最終日':data_date,
         '確定週最終日':str(w.index[-1].date()) if len(w) else 'なし'}
    return row, x, w, dc, wc_pairs


def style(fig,title,height=370,ytitle=''):
    fig.update_layout(title=dict(text=title,font=dict(size=16)),height=height,template='plotly_white',
        paper_bgcolor='white',plot_bgcolor='white',font=dict(color='#111',size=12),
        legend=dict(orientation='h',y=-.22),margin=dict(l=12,r=16,t=52,b=100),hovermode='x unified')
    fig.update_yaxes(title=ytitle,gridcolor='#e6e6e6',automargin=True)
    fig.update_xaxes(automargin=True,gridcolor='#f0f0f0')
    return fig


def rs_chart(asset,comparisons,title):
    fig=go.Figure(); colors=['#1769aa','#d17c00']; idx=asset.tail(180).index
    for i,(name,benchmark) in enumerate(comparisons.items()):
        line=asset.reindex(idx)/benchmark.reindex(idx); valid=line.dropna()
        if valid.empty: continue
        line=line/valid.iloc[0]*100
        fig.add_trace(go.Scatter(x=line.index,y=line,name=name,line=dict(color=colors[i%2],width=2),connectgaps=False))
        if i==0: fig.add_trace(go.Scatter(x=line.index,y=line.rolling(20).mean(),name='RSの20日平均',line=dict(color='#777',dash='dot')))
    fig.add_hline(y=100,line_dash='dash',line_color='#999')
    return style(fig,title,360,'相対強度（開始=100）')


def price_chart(d,title,unit,weekly=False):
    x=indicators(d); ma=x.Close.rolling(30).mean() if weekly else None; x=x.tail(180)
    fig=go.Figure(go.Candlestick(x=x.index,open=x.Open,high=x.High,low=x.Low,close=x.Close,name='価格',
        increasing_line_color='#d62728',increasing_fillcolor='#d62728',decreasing_line_color='#16834a',decreasing_fillcolor='#16834a'))
    lines={'30週線':ma.reindex(x.index)} if weekly else {f'{n}日線':x[f'MA{n}'] for n in (20,50,200)}
    for (name,line),color in zip(lines.items(),['#2878b5','#d17c00','#8057a6']):
        fig.add_trace(go.Scatter(x=x.index,y=line,name=name,line=dict(color=color,width=1.5)))
    fig.add_trace(go.Scatter(x=x.index,y=x['雲A'],name='雲A',line=dict(color='#a68ab8',width=.8)))
    fig.add_trace(go.Scatter(x=x.index,y=x['雲B'],name='雲B',line=dict(color='#b28bc7',width=.8),fill='tonexty',fillcolor='rgba(145,105,170,.15)'))
    fig.update_xaxes(rangeslider_visible=False,type='category',nticks=7,tickformat='%Y-%m-%d')
    # String categories remove non-session gaps while keeping readable dates.
    for trace in fig.data: trace.x=x.index.strftime('%Y-%m-%d')
    return style(fig,title,490,f'調整後価格（{unit}）')


def flow_charts(x):
    x=x.tail(160); fig=go.Figure(go.Scatter(x=x.index,y=x.CMF20,name='CMF20',line=dict(color='#7b3294')))
    for y in (0,.05,-.05): fig.add_hline(y=y,line_dash='dash' if y==0 else 'dot',line_color='#888')
    f2=go.Figure(); avg=x.Volume.rolling(20).mean().replace(0,np.nan)
    for col,name,color in [('OBV','OBV','#d17c00'),('ADL','A/D','#167c80')]:
        base=x[col].dropna()
        if len(base): f2.add_trace(go.Scatter(x=x.index,y=(x[col]-base.iloc[0])/avg,name=name,line=dict(color=color)))
    f2.add_hline(y=0,line_dash='dash',line_color='#888')
    return style(fig,'CMF20｜買い・売り圧力の参考',330,'CMF'),style(f2,'OBV・A/D｜累積売買圧力の変化',330,'20日平均出来高換算')


def canonical(s): return re.sub(r'[\s・･（）()、,－―−-]','',unicodedata.normalize('NFKC',str(s)))


def parse_jpx(frame):
    frame=frame.copy(); frame.columns=[str(c).strip() for c in frame.columns]
    need=['コード','銘柄名','市場・商品区分','17業種区分']
    if not set(need).issubset(frame.columns): raise ValueError('JPXの列名が変更された可能性があります')
    mapping={canonical(v):k for k,v in JP.items()}
    frame=frame[frame['市場・商品区分'].astype(str).str.contains('内国株式',regex=False)].copy()
    out=pd.DataFrame({'Ticker':frame['コード'].map(lambda x:normalize_ticker(x,'日本株')),
        '名称':frame['銘柄名'],'SectorETF':frame['17業種区分'].map(lambda x:mapping.get(canonical(x))),
        '市場':frame['市場・商品区分'],'規模':frame.get('規模区分',pd.Series('',index=frame.index))})
    out=out.dropna(subset=['Ticker','SectorETF']).drop_duplicates('Ticker')
    if out.empty: raise ValueError('JPXの業種分類を取得できません')
    out['優先']=out['規模'].astype(str).map(lambda x:0 if 'Core30' in x else 1 if 'Large70' in x else 2 if 'Mid400' in x else 3 if 'Small' in x else 4)
    out['市場順']=out['市場'].astype(str).map(lambda x:0 if 'プライム' in x else 1 if 'スタンダード' in x else 2)
    return out.sort_values(['優先','市場順','Ticker'])


@st.cache_data(ttl=86400,show_spinner=False)
def jpx_universe():
    headers={'User-Agent':'Mozilla/5.0'}; urls=[]
    try:
        r=requests.get(JPX_PAGE,headers=headers,timeout=15); r.raise_for_status()
        urls=[urljoin(JPX_PAGE,u) for u in re.findall(r'href=[\"\']([^\"\']*data_j[^\"\']*\.xlsx?)[\"\']',r.text,re.I)]
    except Exception: pass
    urls+=['https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.'+ext for ext in ('xlsx','xls')]
    errors=[]
    for url in dict.fromkeys(urls):
        try:
            r=requests.get(url,headers=headers,timeout=20); r.raise_for_status()
            engine='xlrd' if r.content.startswith(b'\xd0\xcf') else 'openpyxl'
            raw=pd.read_excel(BytesIO(r.content),dtype=str,engine=engine)
            return parse_jpx(raw),url,''
        except Exception as e: errors.append(str(e))
    return pd.DataFrame(columns=['Ticker','名称','SectorETF']),JPX_PAGE,' / '.join(errors)


@st.cache_data(ttl=86400,show_spinner=False)
def top_holdings(etf,limit):
    try:
        x=yf.Ticker(etf).funds_data.top_holdings
        if x is not None and not x.empty:
            return list(dict.fromkeys(t for v in x.index[:limit] if (t:=normalize_ticker(v,'米国株'))))
    except Exception: pass
    return []


def checks_view(labels,pairs):
    for label,pair in zip(labels,pairs):
        ok=compare(*pair)
        st.write(f"{'✅' if ok is True else '⚪' if ok is None else '○'} {label}：{'成立' if ok is True else 'データ不足' if ok is None else '未成立'} ｜ {fmt(pair[0])} / 基準 {fmt(pair[1])}")


def explain(row):
    if row['状態'].startswith('データ不足'): return '価格の不足や日付の不一致があるため、現在の状態を判定できません。'
    parts=[f"20日RSは{fmt(row['20日RS(%)'],suffix='%',signed=True)}。"]
    if finite(row['20日RS(%)']): parts.append('市場より相対的に強い状態です。' if row['20日RS(%)']>0 else '市場に対して相対的に弱い状態です。')
    if finite(row['20日株価(%)']): parts.append('価格自体は上昇しています。' if row['20日株価(%)']>0 else '価格自体は上昇していません。')
    if finite(row['20日RSの5日改善(ポイント)']): parts.append('最近の相対強度は改善しています。' if row['20日RSの5日改善(ポイント)']>0 else '最近の相対強度の改善は確認できません。')
    parts.append(f"週足条件は{row['週足成立数']}。日足は{row['日足雲状況']}、週足は{row['週足雲']}です。")
    return ''.join(parts)


def report_row(r):
    return '｜'.join(f'{k} {fmt(v,signed=True) if isinstance(v,(float,np.floating)) else v}' for k,v in r.items())


def main():
    st.set_page_config(page_title='日米セクター改善・第2ステージ探索',page_icon='📈',layout='wide')
    st.title('日米セクター改善・第2ステージ探索'); st.caption(f'v{VERSION}｜市場 → セクター → 個別株 → ChatGPT相談')
    with st.sidebar:
        st.header('分析設定'); market=st.radio('分析する市場',['日本株','米国株'])
        sectors,benchmark,bname,calendar,tz,unit=CONFIG[market]
        lookback=st.selectbox('セクター比較期間',[5,20,60],index=1,format_func=lambda n:f'{n}営業日')
        limit=st.slider('自動取得する代表銘柄数',10,40,20,5,key=f'limit_{market}')
        manual=st.text_input('個別株を追加（カンマ区切り）',placeholder='7203, 6857, 8306' if market=='日本株' else 'NVDA, MSFT, GOOG',key=f'manual_{market}')
        upload=st.file_uploader('銘柄一覧CSV（Ticker,SectorETF）',type=['csv'],key=f'upload_{market}')
        if st.button('株価・銘柄一覧を再取得'):
            download_prices.clear(); top_holdings.clear(); jpx_universe.clear(); market_schedule.clear(); st.rerun()
    st.caption(f'{market}｜比較対象：{bname}｜{len(sectors)}セクター｜調整後価格（{unit}）')
    now=pd.Timestamp.now(tz='UTC'); today=now.tz_convert(tz).date()
    try:
        schedule=market_schedule(calendar,tz,str(today)); closed=schedule.index[schedule.market_close+pd.Timedelta(minutes=20)<=now]
        if not len(closed): raise ValueError('取引日カレンダーが空です')
    except Exception as e: st.error(f'取引日カレンダーの取得エラー：{e}'); return
    expected=closed[-1]
    with st.spinner('市場とセクターの確定日足を取得中…'):
        data,errors=download_prices(tuple([benchmark,*sectors]),str(expected.date()))
    if benchmark not in data: st.error(f'{benchmark}の価格を取得できません。再取得してください。'); return
    observed=data[benchmark].index.intersection(closed)
    if observed.empty: st.error('市場の確定足がありません'); return
    asof=observed[-1]; sessions=closed[closed<=asof]
    market_df=align(data[benchmark],sessions); mx=indicators(market_df); mw=weekly_bars(market_df,schedule,asof)
    st.info(f'市場の取得済み確定日足：{asof.date()}｜予定上の最新確定足：{expected.date()}（取引終了20分後から対象）')
    if asof!=expected: st.warning('市場データの更新が遅れています。最新の相場を示すものではありません。')
    rows=[]; details={}; aligned={}
    for t,name in sectors.items():
        if t not in data: rows.append({'ETF':t,'セクター':name,'状態':'データ不足・比較対象外'}); continue
        d=align(data[t],sessions); aligned[t]=d
        result=evaluate(d,market_df,schedule,asof); details[t]=result; rows.append({'ETF':t,'セクター':name,**result[0]})
    summary=pd.DataFrame(rows); rankcol=f'{lookback}日RS(%)'
    if rankcol not in summary: summary[rankcol]=np.nan
    summary=summary.sort_values(rankcol,ascending=False,na_position='last').reset_index(drop=True)
    valid=summary.loc[summary[rankcol].notna(),'ETF'].tolist()
    if len(valid)!=len(sectors): st.warning(f'比較可能：{len(valid)}/{len(sectors)}業種。全業種の順位ではありません。欠損銘柄は順位から除外します。')
    if errors:
        with st.expander('取得エラー'): st.write(errors)
    a,b,c,d=st.tabs(['① 市場とセクター','② 指標と週足の壁','③ セクター内の個別株','④ ChatGPTに相談'])
    with a:
        st.subheader('市場全体の現在地'); wm=mw.Close.rolling(30).mean(); delta=last(wm.diff(4)); dd=last((mx.Close/mx.Close.rolling(252).max()-1)*100)
        p,q,r,s=st.columns(4); p.metric('市場20営業日',fmt(ret(mx.Close,20),suffix='%',signed=True)); q.metric('30週線',fmt(last(wm))); r.metric('30週線4週変化',fmt(delta,signed=True)); s.metric('252日高値から',fmt(dd,suffix='%'))
        if all(map(finite,[last(mw.Close),last(wm),delta])):
            if last(mw.Close)<last(wm) and delta<0: st.warning('市場は週足で弱い状態です。')
            elif last(mw.Close)>last(wm) and delta>0: st.success('市場は週足で上昇基調です。')
            else: st.info('市場の週足は移行中、または条件が混在しています。')
        st.plotly_chart(price_chart(market_df,'市場全体｜日足',unit),use_container_width=True)
        st.subheader(f'{len(sectors)}セクターの比較'); st.caption('RSは市場に対する価格比の変化率です。市場との差は騰落率の単純な差で、RSとは異なります。')
        if valid:
            ranked=summary[summary[rankcol].notna()].copy(); labels=ranked['セクター']+' '+ranked.ETF.str.replace('.T','',regex=False)
            fig=go.Figure(go.Bar(x=ranked[rankcol],y=labels,orientation='h',marker_color=['#d62728' if x>=0 else '#16834a' for x in ranked[rankcol]],text=ranked[rankcol].map(lambda x:f'{x:+.2f}%'),textposition='outside',cliponaxis=False))
            fig.update_yaxes(autorange='reversed'); fig.add_vline(x=0,line_color='#777'); fig.update_layout(showlegend=False)
            st.plotly_chart(style(fig,f'{lookback}営業日 RS順位',max(390,34*len(valid)+130),'業種'),use_container_width=True)
            st.write('**RS上位：**'+'、'.join(sectors[t] for t in valid[:3]))
        cols=['ETF','セクター','状態','成立数','週足成立数',rankcol,'市場との差(ポイント)','日足雲状況','雲までATR','CMF20','CMF20の5日変化','OBV20変化','OBV20の5日変化','A/D20変化','A/D20の5日変化','20日平均売買代金（概算）','データ最終日']
        st.dataframe(summary[[k for k in cols if k in summary]],hide_index=True,use_container_width=True)
        with st.expander('全業種の詳細数値'): st.dataframe(summary,hide_index=True,use_container_width=True)
        st.download_button('セクター比較CSVを保存',summary.to_csv(index=False).encode('utf-8-sig'),f'sectors_{market}.csv','text/csv')
        st.markdown('**RSラインの比較（全セクター）**')
        fig=go.Figure(); idx=market_df.tail(120).index
        for t in valid:
            line=aligned[t].Close.reindex(idx)/market_df.Close.reindex(idx)
            if not finite(line.iloc[0]): continue
            fig.add_trace(go.Scatter(x=line.index,y=line/line.iloc[0]*100,name=sectors[t],connectgaps=False))
        fig.add_hline(y=100,line_dash='dash'); st.plotly_chart(style(fig,'全業種の相対強度（共通初日=100）',520,'RS'),use_container_width=True)
        st.write('市場より底堅い＝市場より下がりにくい場合も含みます。改善初期＝日足4条件のうち3つ以上。第2ステージ初期＝確定週足5条件すべて成立。')
    with b:
        if not details: st.warning('セクターデータなし')
        else:
            t=st.selectbox('確認するセクター',list(details),format_func=lambda t:f'{t}｜{sectors[t]}',key=f'detail_{market}')
            row,x,w,dc,wc=details[t]; st.subheader(f'{sectors[t]}｜{row["状態"]}'); st.write(explain(row))
            st.markdown('**改善初期の4条件**'); checks_view(DAILY,dc)
            st.plotly_chart(rs_chart(x.Close,{f'対{bname}':market_df.Close},'市場に対するRSライン'),use_container_width=True)
            st.plotly_chart(price_chart(aligned[t],'日足｜20・50・200日線と雲',unit),use_container_width=True)
            st.markdown('**第2ステージ初期の週足5条件**'); checks_view(WEEKLY,wc)
            st.plotly_chart(price_chart(w,'確定週足｜30週線と雲',unit,True),use_container_width=True)
            if finite(row['週足雲上限']) and finite(row['週終値']) and row['週足雲上限']>row['週終値']:
                st.warning(f"週足雲上限まで {fmt(row['週足雲上限']-row['週終値'])}{unit}。上に抵抗があります。")
            st.caption(f"日足の雲：{row['日足雲状況']}｜雲上限との距離（雲内は0）：{fmt(row['雲までATR'],suffix=' ATR')}｜確定週最終日：{row['確定週最終日']}")
            for f in flow_charts(x): st.plotly_chart(f,use_container_width=True)
            st.write('CMF20は出来高と終値位置から見た売買圧力。OBVは上昇日と下落日の出来高の累積差、A/Dは終値位置を加味した累積売買圧力です。ETF自体の出来高であり、業種への実際の資金流入額ではありません。')
    stock_table=pd.DataFrame(); stock_details={}; stock_sector=None
    with c:
        preferred=[t for t in valid if details[t][0]['状態'] in PREFERRED]
        show_all=st.checkbox('改善条件外の業種も調査する（参考）',value=False,key=f'all_{market}')
        options=valid if show_all else preferred
        if not options: st.info('改善初期・第2ステージ初期のセクターがありません。参考調査は上のチェックを選択してください。')
        else:
            stock_sector=st.selectbox('個別株を探すセクター',options,format_func=lambda t:f'{t}｜{sectors[t]}',key=f'stocksector_{market}')
            st.caption('候補は買いの推奨ではありません。個別株の分析も同じ基準日を使用します。')
            if st.button('このセクターの個別株を探索',key=f'run_{market}'):
                st.session_state[f'run_sector_{market}']=stock_sector
            if st.session_state.get(f'run_sector_{market}')==stock_sector:
                chosen=stock_sector; names={}; auto=[]; known={}; source=''
                if market=='日本株':
                    with st.spinner('JPXの上場銘柄一覧を取得中…'):
                        universe,url,err=jpx_universe()
                    if err: st.warning('JPX一覧取得に失敗しました。手入力またはCSVで探索できます。'); st.caption(err[:500])
                    else:
                        known=dict(zip(universe.Ticker,universe.SectorETF)); names=dict(zip(universe.Ticker,universe['名称']))
                        auto=universe.loc[universe.SectorETF==chosen,'Ticker'].head(limit).tolist(); source='JPXの17業種分類・規模区分優先（ETF実保有一覧ではない）'
                        st.caption('JPXの月末上場銘柄一覧から同業種の代表銘柄を抽出。全銘柄・実際のETF保有銘柄を網羅するものではありません。'); st.markdown(f'[出典：JPX上場銘柄一覧]({JPX_PAGE})')
                else:
                    with st.spinner('ETF上位保有銘柄を取得中…'): auto=top_holdings(chosen,limit)
                    source='Yahoo Finance ETF上位保有銘柄（取得できた範囲）'
                    if not auto: st.warning('ETF構成銘柄を取得できません。手入力またはCSVを利用してください。')
                entered=[]; invalid=[]
                for v in re.split(r'[,、;\s]+',manual.strip()):
                    if not v: continue
                    t=normalize_ticker(v,market)
                    if t: entered.append(t)
                    else: invalid.append(v)
                csv=[]
                if upload is not None:
                    try:
                        try: u=pd.read_csv(BytesIO(upload.getvalue()),dtype=str,encoding='utf-8-sig')
                        except UnicodeDecodeError: u=pd.read_csv(BytesIO(upload.getvalue()),dtype=str,encoding='cp932')
                        if not {'Ticker','SectorETF'}.issubset(u.columns): raise ValueError('Ticker,SectorETF列が必要')
                        for _,rr in u.dropna(subset=['Ticker','SectorETF']).iterrows():
                            if normalize_ticker(rr.SectorETF,market)==chosen:
                                t=normalize_ticker(rr.Ticker,market)
                                if t: csv.append(t)
                    except Exception as e: st.error(f'CSV読込エラー：{e}')
                sample=pd.DataFrame({'Ticker':['7203','7267','7201'] if market=='日本株' else ['XOM','CVX','COP'],'SectorETF':['1622']*3 if market=='日本株' else ['XLE']*3})
                st.download_button('銘柄CSVの入力例',sample.to_csv(index=False).encode('utf-8-sig'),f'candidate_{market}.csv','text/csv')
                if invalid: st.warning('形式が正しくないコード：'+'、'.join(invalid))
                all_t=list(dict.fromkeys([*auto,*csv,*entered])); wrong=[t for t in all_t if t in known and known[t]!=chosen]
                if wrong: st.warning('JPX分類で別業種の銘柄を除外：'+'、'.join(wrong))
                all_t=[t for t in all_t if t not in wrong and t not in sectors and t!=benchmark]
                if len(all_t)>100: st.warning('通信負荷を抑えるため、1回の探索を先頭100銘柄に制限します。')
                tickers=tuple(all_t[:100]); st.caption(f'自動候補 {len(auto)}件／CSV {len(csv)}件／手入力 {len(entered)}件／実際の探索 {len(tickers)}件。所属不明の手入力・CSV銘柄は参考比較です。')
                if not tickers: st.info('左の入力欄に銘柄コードを追加してください。')
                else:
                    with st.spinner(f'{len(tickers)}銘柄の価格を取得中…'): prices,stock_errors=download_prices(tickers,str(expected.date()))
                    stock_rows=[]
                    for t in tickers:
                        membership='JPX業種確認' if t in known else 'ETF上位保有' if t in auto and market=='米国株' else '所属未確認（参考）'
                        base={'銘柄':t,'名称':names.get(t,''),'セクターETF':chosen,'所属':membership}
                        if t not in prices: stock_rows.append({**base,'状態':'データ不足・比較対象外'}); continue
                        raw=align(prices[t],sessions); result=evaluate(raw,market_df,schedule,asof,aligned[chosen]); stock_details[t]=(raw,result)
                        stock_rows.append({**base,**result[0]})
                    stock_table=pd.DataFrame(stock_rows)
                    if '20日対セクターRS(%)' in stock_table: stock_table=stock_table.sort_values(['20日対セクターRS(%)','20日RS(%)'],ascending=False,na_position='last')
                    cols=['銘柄','名称','所属','状態','20日対セクターRS(%)','20日RS(%)','終値','20日線','50日線','週足成立数','週終値','30週線','日足雲状況','週足雲','週出来高比','データ最終日']
                    st.dataframe(stock_table[[k for k in cols if k in stock_table]],hide_index=True,use_container_width=True)
                    st.download_button('個別株の詳細CSV',stock_table.to_csv(index=False).encode('utf-8-sig'),f'stocks_{chosen}.csv','text/csv')
                    if stock_details:
                        pick=st.selectbox('詳しく見る銘柄',[t for t in stock_table['銘柄'] if t in stock_details],key=f'pick_{market}_{chosen}',format_func=lambda t:f'{t} {names.get(t,"")}')
                        raw,(row,x,w,dc,wc)=stock_details[pick]; st.write(f'**{row["状態"]}**｜対業種RS20日 {fmt(row["20日対セクターRS(%)"],suffix="%",signed=True)}'); st.write(explain(row))
                        st.plotly_chart(rs_chart(x.Close,{'対セクター':aligned[chosen].Close,f'対{bname}':market_df.Close},'個別株の相対強度'),use_container_width=True)
                        st.plotly_chart(price_chart(raw,f'{pick}｜日足',unit),use_container_width=True)
                        st.plotly_chart(price_chart(w,f'{pick}｜確定週足',unit,True),use_container_width=True)
                        with st.expander('個別株の週足5条件'): checks_view(WEEKLY,wc)
                    if stock_errors:
                        with st.expander('取得できない個別株'): st.write(stock_errors)
                    st.caption('候補元：'+source)
    with d:
        st.subheader('ChatGPTに渡す相談文'); st.write('下のコード枠のコピーアイコンでコピーし、ChatGPTへ貼り付けてください。')
        if not details: st.warning('相談用データなし')
        else:
            options=list(details); default=stock_sector if stock_sector in options else next((t for t in valid if details[t][0]['状態'] in PREFERRED),options[0])
            selected=st.selectbox('相談するセクター',options,index=options.index(default),format_func=lambda t:f'{t}｜{sectors[t]}',key=f'chat_{market}')
            stock_report='個別株：指定なし'
            if selected==stock_sector and not stock_table.empty:
                pick=st.selectbox('相談する個別株（任意）',['指定しない',*stock_table['銘柄'].tolist()],key=f'chatstock_{market}_{selected}')
                if pick!='指定しない': stock_report=report_row(stock_table.loc[stock_table['銘柄']==pick].iloc[0].to_dict())
            else:
                pick=st.text_input('個別株コード（任意・未比較）',key=f'chatmanual_{market}_{selected}')
                if pick: stock_report=f'個別株 {pick}（価格未取得）'
            report='\n'.join([f'【{market}市場・セクター改善の相談 v{VERSION}】',f'分析日：{asof.date()}／予定最新確定日：{expected.date()}／通貨：{unit}',
                f'市場 {bname}｜20日 {fmt(ret(mx.Close,20),suffix="%",signed=True)}｜30週線 {fmt(last(mw.Close.rolling(30).mean()))}｜30週線4週変化 {fmt(last(mw.Close.rolling(30).mean().diff(4)),signed=True)}｜252日高値から {fmt(last((mx.Close/mx.Close.rolling(252).max()-1)*100),suffix="%")}',
                f'【{len(sectors)}セクターの状況】比較可能 {len(valid)}業種',*[report_row(r.to_dict()) for _,r in summary.iterrows()],
                '【選択セクター】',f'{selected} {sectors[selected]}',report_row(details[selected][0]),stock_report,
                '【ChatGPTへのお願い】', 'このデータだけを使い、初心者向けの自然な日本語で最初に結論を説明してください。市場全体、業種の改善、RS・CMF・OBV・A/D、週足の抵抗、第2ステージ成立・未成立条件を分けてください。データ不足や日付不一致を明記し、資金流入や利益を保証せず、事実と解釈を区別してください。'])
            st.code(report,language=None); st.download_button('相談文をテキストで保存',report.encode('utf-8'),f'consult_{market}.txt','text/plain')
    with st.expander('判定ルールと注意点'):
        st.write('改善初期候補：日足4条件中3つ以上。第2ステージ初期：確定週足5条件すべて成立。これは元プログラムの独自スクリーニングであり、一般的な第2ステージの全定義ではありません。')
        st.write('日足は取引カレンダーの終了20分後を対象とします。祝日や米国短縮取引も考慮します。週足は予定された最終営業日までのデータを使用します。カレンダーの臨時変更や価格提供元の遅れはあり得ます。欠損を前日価格で補いません。')
        st.write('RSは配当・分割調整後のETF価格比です。価格は実際の現在の注文価格とは異なる場合があります。日本の業種ETFには売買が少ないものもあるため、出来高条件やCMFなどを過信しないでください。平均売買代金は調整後終値×出来高による概算で、実際の取引代金ではありません。')
        st.write('週足一目均衡表は26本先行表示された雲をその日付で照合します。雲の両線がそろわない場合は判定しません。条件の成立数は上昇確率ではなく、将来の利益は保証されません。')
        st.write('個別株の自動候補は最新の公開分類・保有情報から抽出し、過去時点の銘柄構成を再現するバックテストではありません。')


if __name__=='__main__': main()
