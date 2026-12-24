"""ブラウザ試験専用．実SAMの画面を模擬ワーカーで検証する通信差し替え．"""
import json

def use_mock_sam(page):
    def jobs(route):
        if route.request.method=='POST':
            data=route.request.post_data_json
            route.continue_(post_data=json.dumps(dict(data,model='mock')))
        else:
            response=route.fetch()
            if response.ok:
                # UI上は固定SAM．保存済みの合成試験ジョブだけを同モデル扱いにする．
                route.fulfill(response=response,json=[dict(row,model='sam3') for row in response.json()])
            else:route.fulfill(response=response)
    page.route('**/jobs',jobs)
