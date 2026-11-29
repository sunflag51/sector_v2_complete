日米セクター改善・第2ステージ探索 v2.0.0

【GitHub / Streamlit Community Cloud での使い方】
1. 既存の main.py と requirements.txt のバックアップを取るか、新しいリポジトリを作ります。
2. このフォルダの main.py と requirements.txt を同じ階層に置き、コミットします。
3. Streamlit Community Cloud で main.py をアプリの起動ファイルに設定します。
   新規アプリを作る場合、Python 3.11 または 3.12 を推奨します。
   既存アプリを更新する場合、依存関係が更新されたことを確認し、必要なら Reboot app を実行します。
4. iPhone の Safari で Streamlit のアプリURLを開きます。
5. 左上メニューでサイドバーを開き、「日本株」または「米国株」を選択します。
6. ①市場とセクター → ②指標と週足の壁 → ③個別株探索ボタン → ④ChatGPT相談 の順に使えます。

【ローカルでの起動】
python -m pip install -r requirements.txt
python -m streamlit run main.py

【個別株の入力】
日本株：7203,6857,8306 のように入力できます。末尾 .T は自動補完されます。
日本株の自動候補は JPX 公開の最新月末上場銘柄一覧から同じ17業種の銘柄を規模区分優先で選びます。
ETFの実際の保有銘柄一覧とは異なります。取得に失敗した場合は手入力またはCSVをご利用ください。
米国株の自動候補は Yahoo Finance で取得できたETF上位保有銘柄です。
CSVは Ticker,SectorETF の2列。例：7203,1622。
所属未確認の銘柄は参考比較として表示します。JPX分類で別業種と分かる銘柄は除外します。
1回100銘柄まで。全上場銘柄の完全探索ではありません。

【判定・データ】
元の改善初期4条件／週足5条件を維持しています。
日本株は TOPIX連動ETF 1306.T、米国株は SPY を使用します。
取引終了から20分後に日足を使用対象にします。週足は取引カレンダーで週の最終営業日が終了した場合のみ対象です。
直近210営業日の比較価格がそろわない場合、順位・状態判定から除外します。
分配金・分割調整後価格のため実際の取引価格とは異なる場合があります。
出来高はETFの取引に関する参考値で、資金流入額ではありません。
公開銘柄一覧の現在の分類で探索するもので、バックテストではありません。

【確認状況】
Python構文チェック済み。模擬データで週足5条件、欠損、価格遅延、祝日週、コード変換、JPX列解析、グラフ生成をテスト済み。
実際のYahoo Finance/JPXへの通信およびStreamlit Cloudでの起動は未確認です。
公開サイトやデータ提供元の仕様変更、通信制限等により一部機能が動作しない場合があります。

出典：
https://www.jpx.co.jp/equities/products/etfs/issues/01.html
https://www.jpx.co.jp/markets/statistics-equities/misc/01.html
https://www.jpx.co.jp/equities/trading/domestic/01.html
