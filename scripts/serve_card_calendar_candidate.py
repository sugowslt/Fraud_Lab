"""Opt-in loopback-only candidate API; existing model services are unchanged."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import argparse,json,threading

MAX_BODY_BYTES=64*1024*1024
THRESHOLD=.6241546869277954

def unique_object(pairs):
    result={}
    for name,value in pairs:
        if name in result:raise ValueError('Duplicate JSON field')
        result[name]=value
    return result

def invalid_constant(value):
    raise ValueError('Non-finite JSON constant')

class CandidateServer(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,port,runner):
        self.runner=runner;self.slots=threading.BoundedSemaphore(2)
        super().__init__(('127.0.0.1',port),Handler)

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    server_version='FraudLabCandidate/1'
    sys_version=''

    def log_message(self,*args):
        pass  # Do not log transaction payloads or identifiers.

    def reply(self,status,value):
        body=json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
        self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff');self.send_header('Connection','close')
        self.end_headers();self.wfile.write(body);self.close_connection=True

    def do_GET(self):
        if self.path!='/health':return self.reply(404,{'error':'Unknown route'})
        self.server.runner.assert_unchanged()
        return self.reply(200,{'status':'ready','modelVersion':'tabm-calendar-C-v1-epoch9-candidate',
                              'modelWeightsSha256':self.server.runner.initial_fingerprint,'threshold':THRESHOLD,
                              'historyPolicy':'Strictly prior hour buckets; no truncation','historyLimitRows':40000,
                              'bodyLimitBytes':MAX_BODY_BYTES,'deploymentReady':False})

    def do_POST(self):
        if self.path!='/score/card/calendar-candidate':return self.reply(404,{'error':'Unknown route'})
        if self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length',[]))!=1:
            return self.reply(400,{'error':'One Content-Length and no transfer encoding required'})
        raw_length=self.headers.get('Content-Length','')
        if len(raw_length)>10 or not raw_length.isascii() or not raw_length.isdecimal():return self.reply(400,{'error':'Invalid Content-Length'})
        length=int(raw_length)
        if length<1 or length>MAX_BODY_BYTES:return self.reply(413,{'error':'Request size outside supported range'})
        if self.headers.get('Content-Type','').split(';')[0].strip().lower()!='application/json':
            return self.reply(415,{'error':'application/json required'})
        if not self.server.slots.acquire(blocking=False):return self.reply(503,{'error':'Candidate worker busy'})
        try:
            self.connection.settimeout(10)
            body=self.rfile.read(length)
            if len(body)!=length:return self.reply(400,{'error':'Incomplete request'})
            request=json.loads(body.decode('utf-8'),object_pairs_hook=unique_object,parse_constant=invalid_constant)
            from card_calendar_candidate import score_request
            result=score_request(request,self.server.runner)
            return self.reply(200,result)
        except (UnicodeError,ValueError,TypeError,KeyError,OverflowError,RecursionError) as exc:
            return self.reply(400,{'error':str(exc)})
        except TimeoutError:
            return self.reply(408,{'error':'Request timed out'})
        finally:
            self.server.slots.release()

def main():
    p=argparse.ArgumentParser();p.add_argument('--model-root',type=Path,required=True)
    p.add_argument('--manifest-sha256',required=True);p.add_argument('--port',type=int,default=18081)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--authorize-server',action='store_true')
    args=p.parse_args()
    if not args.authorize_server:
        print('DISARMED: no assets loaded and no listening socket opened.');return
    if not 0<=args.port<=65535:raise ValueError('Invalid local port')
    from card_tabm_runtime import FixedRunner,verify_model_root
    verify_model_root(args.model_root,args.manifest_sha256)
    runner=FixedRunner(args.model_root,'cpu',args.threads)
    with CandidateServer(args.port,runner) as server:
        print(json.dumps({'status':'ready','host':'127.0.0.1','port':server.server_address[1],
                          'modelWeightsSha256':runner.initial_fingerprint,'deploymentReady':False}),flush=True)
        try:server.serve_forever(poll_interval=.25)
        except KeyboardInterrupt:pass

if __name__=='__main__':main()
