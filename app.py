# Sofia IA - API en Python puro (sin librerias externas)
# Abre IA.bin, carga los pesos y responde por HTTP.
# Endpoints:
#   GET  /            -> pagina de chat
#   GET  /health      -> estado de la IA
#   GET  /info        -> datos del IA.bin
#   GET  /IA.bin      -> descargar el IA.bin publico
#   POST /chat        -> {"mensaje": "hola", "session_id": "bro"}
#   GET  /chat?mensaje=hola
import array
import binascii
import json
import math
import os
import re
import struct
import sys
import threading
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BIN_PATH = os.path.join(BASE_DIR, "IA.bin")

ALIASES = {
    'ola': 'hola', 'holaa': 'hola', 'ases': 'haces', 'ase': 'hace',
    'as': 'haz', 'asme': 'haz', 'hazme': 'haz', 'crea': 'crear',
    'habla': 'hablar', 'andas': 'andamos', 'charlamos': 'hablamos',
    'hablemos': 'hablamos', 'sigues': 'sigue', 'repitelo': 'repite eso',
    'explicame': 'que quieres decir', 'k': 'que', 'ke': 'que', 'q': 'que',
    'xq': 'por que', 'porfa': 'por favor', 'bn': 'bien', 'grax': 'gracias',
    'eta': 'estas', 'tas': 'estas', 'hase': 'haces', 'kiero': 'quiero',
    'kieres': 'quieres', 'guta': 'gusta', 'cabayo': 'caballo',
    'bisicleta': 'bicicleta', 'aburido': 'aburrido', 'contenta': 'contento',
    'dinosario': 'dinosaurio', 'dinosauro': 'dinosaurio',
    'cuantoo': 'cuanto', 'alegree': 'alegre', 'robotito': 'robot',
    'ninoo': 'nino', 'grasias': 'gracias',
}
NUM_WORDS = {'0': 'cero', '1': 'uno', '2': 'dos', '3': 'tres', '4': 'cuatro',
             '5': 'cinco', '6': 'seis', '7': 'siete', '8': 'ocho',
             '9': 'nueve', '10': 'diez', '11': 'once', '12': 'doce',
             '20': 'veinte'}
NUM_VALUES = {'cero': 0, 'uno': 1, 'dos': 2, 'tres': 3, 'cuatro': 4,
              'cinco': 5, 'seis': 6, 'siete': 7, 'ocho': 8, 'nueve': 9,
              'diez': 10, 'once': 11, 'doce': 12, 'veinte': 20}
VALUE_WORDS = ['cero', 'uno', 'dos', 'tres', 'cuatro', 'cinco', 'seis',
               'siete', 'ocho', 'nueve', 'diez', 'once', 'doce', 'trece',
               'catorce', 'quince', 'dieciseis', 'diecisiete', 'dieciocho',
               'diecinueve', 'veinte']
TOPIC_WORDS = {
    'animales': ['caballo', 'perro', 'gato', 'dinosaurio', 'animal',
                 'pajaro', 'pez', 'leon', 'elefante', 'conejo', 'tortuga',
                 'mariposa'],
    'comida': ['pizza', 'comida', 'pan', 'queso', 'manzana', 'banana',
               'arroz', 'pollo', 'huevo', 'leche', 'cafe', 'chocolate',
               'comiste', 'cenaste'],
    'jugar': ['jugar', 'juego', 'futbol', 'pelota', 'ajedrez', 'carrera',
              'torneo'],
    'la escuela': ['escuela', 'libro', 'lapiz', 'maestro', 'clase', 'tarea'],
    'la familia': ['familia', 'mama', 'papa', 'hermano', 'hermana',
                   'abuela'],
    'lugares': ['playa', 'parque', 'casa', 'bosque', 'ciudad', 'rio',
                'montana'],
    'ciencia': ['robot', 'planeta', 'estrella', 'luna', 'sol', 'cohete',
                'ciencia'],
    'cuentos': ['cuento', 'historia', 'dragon', 'princesa', 'pirata'],
}


class Sofia:
    def __init__(self, bin_path):
        with open(bin_path, 'rb') as f:
            data = f.read()
        magic = data[:8].decode('utf-8', 'replace')
        if magic == 'SOFIAIA2':
            raise ValueError('ese es un IA.bin de una version anterior')
        if magic != 'SOFIAIA3':
            raise ValueError('ese archivo no es un IA.bin de Sofia')
        off = 8
        (self.version, self.vocab_size, self.D, self.H,
         self.param_count) = struct.unpack_from('<IIIII', data, off)
        off += 20
        self.final_loss, self.exact_acc = struct.unpack_from('<ff', data, off)
        off += 8
        self.vocab = []
        for _ in range(self.vocab_size):
            ln = struct.unpack_from('<H', data, off)[0]
            off += 2
            self.vocab.append(data[off:off + ln].decode('utf-8'))
            off += ln
        meta_len = struct.unpack_from('<I', data, off)[0]
        off += 4
        self.metadata = json.loads(data[off:off + meta_len].decode('utf-8'))
        off += meta_len
        weight_bytes = self.param_count * 4
        weights = array.array('f')
        weights.frombytes(data[off:off + weight_bytes])
        if sys.byteorder == 'big':
            weights.byteswap()
        off += weight_bytes
        stored_crc = struct.unpack_from('<I', data, off)[0]
        self.crc_ok = stored_crc == (binascii.crc32(data[:off]) & 0xFFFFFFFF)
        self.max_pos = self.metadata.get('max_pos', 16)
        n_intent = len(self.metadata.get('intent_labels') or []) or 9
        n_emo = len(self.metadata.get('emotion_labels') or []) or 5
        V, D, H = self.vocab_size, self.D, self.H
        shapes = [('E', V * D), ('P', self.max_pos * D), ('Wenc', H * D),
                  ('benc', H), ('Wxe', H * D), ('Whe', H * H),
                  ('benc_rnn', H), ('genc', H), ('Wq', H * H),
                  ('Wk', H * H), ('gatt', H), ('Wx', H * D),
                  ('Wh', H * H), ('bdec', H), ('Wout', V * H),
                  ('bout', V), ('Wnext', V * H), ('bnext', V),
                  ('Wintent', n_intent * H), ('bintent', n_intent),
                  ('Wemo', n_emo * H), ('bemo', n_emo)]
        self.W = {}
        p = 0
        for name, size in shapes:
            self.W[name] = weights[p:p + size]
            p += size
        if p != self.param_count:
            raise ValueError('Pesos incompletos en IA.bin')
        self.tok2id = {t: i for i, t in enumerate(self.vocab)}

    # ---------- reconocimiento de texto ----------
    def normalize_raw(self, text):
        t = unicodedata.normalize('NFD', text.lower())
        t = ''.join(c for c in t if not unicodedata.combining(c))
        t = t.replace('+', ' mas ').replace('=', ' igual ')
        t = t.replace('-', ' menos ')
        t = re.sub(r'[^a-z0-9\s]', ' ', t)
        words = t.split()
        out = []
        i = 0
        while i < len(words):
            w = NUM_WORDS.get(words[i], words[i])
            n = words[i + 1] if i + 1 < len(words) else None
            if w == 'como' and n == 'esta':
                out += ['como', 'estas']
                i += 2
                continue
            if w == 'que' and n == 'hace':
                out += ['que', 'haces']
                i += 2
                continue
            out += ALIASES.get(w, w).split(' ')
            i += 1
        if out == ['como', 'te', 'va']:
            return ['que', 'tal']
        return out

    @staticmethod
    def edit_distance(a, b):
        dp = list(range(len(b) + 1))
        for i in range(1, len(a) + 1):
            prev = dp[0]
            dp[0] = i
            for j in range(1, len(b) + 1):
                cur = dp[j]
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1,
                            prev + (0 if a[i - 1] == b[j - 1] else 1))
                prev = cur
        return dp[len(b)]

    def segment_word(self, w):
        if len(w) < 5:
            return None
        memo = {}

        def solve(pos):
            if pos == len(w):
                return []
            if pos in memo:
                return memo[pos]
            best = None
            for end in range(pos + 1, min(len(w), pos + 14) + 1):
                piece = w[pos:end]
                if len(piece) > 1 or piece in 'aoy':
                    if self.tok2id.get(piece, 0) >= 4:
                        rest = solve(end)
                        if rest is not None and (
                                best is None or len(rest) + 1 < len(best)):
                            best = [piece] + rest
            memo[pos] = best
            return best

        seg = solve(0)
        return seg if seg and len(seg) >= 2 else None

    def recognize(self, words):
        out, corrections = [], []
        for w in words:
            if w in self.tok2id:
                out.append(w)
                continue
            seg = self.segment_word(w)
            if seg:
                out += seg
                corrections.append(w + ' -> ' + ' '.join(seg))
                continue
            collapsed = re.sub(r'(.)\1+', r'\1', w)
            if collapsed != w and collapsed in self.tok2id:
                out.append(collapsed)
                corrections.append(w + ' -> ' + collapsed)
                continue
            limit = 1 if len(w) <= 5 else 2
            best, best_dist, best_len_diff = None, 99, 99
            for cand in self.vocab[4:]:
                len_diff = abs(len(cand) - len(w))
                if len_diff > limit:
                    continue
                d = self.edit_distance(w, cand)
                if d < best_dist or (d == best_dist and
                                     len_diff < best_len_diff):
                    best, best_dist, best_len_diff = cand, d, len_diff
            if best and best_dist <= limit:
                out.append(best)
                corrections.append(w + ' -> ' + best)
            else:
                out.append(w)
        return out, corrections

    # ---------- red neuronal ----------
    @staticmethod
    def matvec(W, x, rows, cols):
        y = [0.0] * rows
        for r in range(rows):
            base = r * cols
            s = 0.0
            for c in range(cols):
                s += W[base + c] * x[c]
            y[r] = s
        return y

    def encode_words(self, words):
        W, D, H = self.W, self.D, self.H
        ids = [self.tok2id.get(w, 3) for w in words]
        pooled = [0.0] * D
        enc_states = []
        h_enc = [0.0] * H
        for pos, tid in enumerate(ids):
            emb = [0.0] * D
            for d in range(D):
                emb[d] = W['E'][tid * D + d] + (
                    W['P'][pos * D + d] if pos < self.max_pos else 0.0)
                pooled[d] += emb[d]
            a = self.matvec(W['Wxe'], emb, H, D)
            b = self.matvec(W['Whe'], h_enc, H, H)
            h_enc = [math.tanh(a[i] + b[i] + W['benc_rnn'][i])
                     for i in range(H)]
            enc_states.append(h_enc)
        pooled = [v / max(1, len(ids)) for v in pooled]
        h0 = self.matvec(W['Wenc'], pooled, H, D)
        h0 = [math.tanh(h0[i] + W['genc'][i] * h_enc[i] + W['benc'][i])
              for i in range(H)]
        keys = [self.matvec(W['Wk'], state, H, H) for state in enc_states]
        return {'ids': ids, 'enc_states': enc_states, 'h_enc': h_enc,
                'h0': h0, 'keys': keys}

    def top_from_logits(self, logits, k, exclude_specials=True):
        best = max(logits)
        exps = [math.exp(v - best) for v in logits]
        total = sum(exps)
        order = sorted(range(len(logits)), key=lambda i: -logits[i])
        out = []
        for i in order:
            if exclude_specials and i < 4:
                continue
            out.append({'id': i, 'word': self.vocab[i],
                        'prob': exps[i] / total})
            if len(out) == k:
                break
        return out

    def predict_next(self, words):
        if not words:
            return []
        enc = self.encode_words(words)
        logits = self.matvec(self.W['Wnext'], enc['h_enc'],
                             self.vocab_size, self.H)
        logits = [logits[i] + self.W['bnext'][i]
                  for i in range(self.vocab_size)]
        return self.top_from_logits(logits, 3)

    def classify(self, h0):
        intent_labels = self.metadata.get('intent_labels') or [
            'saludo', 'pregunta', 'emocion', 'juego', 'comida', 'animal',
            'lugar', 'razonamiento', 'otro']
        emotion_labels = self.metadata.get('emotion_labels') or [
            'feliz', 'triste', 'enojado', 'tranquilo', 'neutral']
        il = self.matvec(self.W['Wintent'], h0, len(intent_labels), self.H)
        il = [il[i] + self.W['bintent'][i] for i in range(len(il))]
        el = self.matvec(self.W['Wemo'], h0, len(emotion_labels), self.H)
        el = [el[i] + self.W['bemo'][i] for i in range(len(el))]
        return (intent_labels[max(range(len(il)), key=lambda i: il[i])],
                emotion_labels[max(range(len(el)), key=lambda i: el[i])])

    def infer(self, words):
        W, D, H = self.W, self.D, self.H
        enc = self.encode_words(words)
        ids = enc['ids']
        known = sum(1 for i in ids if i != 3)
        if not words or known == 0:
            return {'text': 'no entiendo amigo dime otra vez', 'ids': ids,
                    'out_ids': [], 'confidence': 0.0, 'intent': 'otro',
                    'emotion': 'neutral', 'focus_word': '', 'next': []}
        h_prev = enc['h0']
        prev = 1
        out_ids, confs = [], []
        attention_sum = [0.0] * len(words)
        for _step in range(16):
            query = self.matvec(W['Wq'], h_prev, H, H)
            scores = []
            for key in enc['keys']:
                s = sum(query[i] * key[i] for i in range(H))
                scores.append(s / math.sqrt(H))
            max_score = max(scores)
            alpha = [math.exp(s - max_score) for s in scores]
            alpha_sum = sum(alpha)
            alpha = [v / alpha_sum for v in alpha]
            context = [0.0] * H
            for pos, a in enumerate(alpha):
                attention_sum[pos] += a
                state = enc['enc_states'][pos]
                for i in range(H):
                    context[i] += a * state[i]
            emb = W['E'][prev * D:prev * D + D]
            a = self.matvec(W['Wx'], emb, H, D)
            b = self.matvec(W['Wh'], h_prev, H, H)
            h = [math.tanh(a[i] + b[i] + W['gatt'][i] * context[i] +
                           W['bdec'][i]) for i in range(H)]
            logits = self.matvec(W['Wout'], h, self.vocab_size, H)
            best = 0
            for i in range(self.vocab_size):
                logits[i] += W['bout'][i]
                if logits[i] > logits[best]:
                    best = i
            total = sum(math.exp(v - logits[best]) for v in logits)
            if best == 2:
                break
            out_ids.append(best)
            confs.append(1.0 / total)
            prev, h_prev = best, h
        text = ' '.join(self.vocab[i] for i in out_ids) or 'no entiendo amigo'
        confidence = sum(confs) / len(confs) if confs else 0.0
        focus = max(range(len(attention_sum)),
                    key=lambda i: attention_sum[i]) if attention_sum else 0
        intent, emotion = self.classify(enc['h0'])
        return {'text': text, 'ids': ids, 'out_ids': out_ids,
                'confidence': confidence, 'intent': intent,
                'emotion': emotion,
                'focus_word': words[focus] if words else '',
                'next': self.predict_next(words)}


# ---------- memoria, contexto y razonamiento (por sesion) ----------
def new_memory():
    return {'name': '', 'favorite': '', 'last_topic': '', 'last_user': '',
            'last_sofia': '', 'turns': 0}


def detect_topic(words):
    for topic, keys in TOPIC_WORDS.items():
        if any(w in keys for w in words):
            return topic
    return ''


def reasoning_answer(words):
    def num(i):
        return NUM_VALUES.get(words[i]) if i < len(words) else None

    if len(words) >= 5 and words[0] == 'cuanto' and words[1] == 'es':
        a, op, b = num(2), words[3], num(4)
        if a is not None and b is not None and op in ('mas', 'menos'):
            r = a + b if op == 'mas' else a - b
            if 0 <= r < len(VALUE_WORDS):
                return {'text': '%s %s %s es %s' % (words[2], op, words[4],
                                                    VALUE_WORDS[r]),
                        'meta': 'razonamiento: %d %s %d = %d' % (
                            a, '+' if op == 'mas' else '-', b, r)}
    if len(words) >= 6 and words[:5] == ['cuanto', 'es', 'la', 'mitad',
                                         'de']:
        a = num(5)
        if a is not None and a % 2 == 0:
            return {'text': 'la mitad de %s es %s' % (words[5],
                                                      VALUE_WORDS[a // 2]),
                    'meta': 'razonamiento: %d / 2 = %d' % (a, a // 2)}
    if len(words) >= 6 and words[:5] == ['cuanto', 'es', 'el', 'doble',
                                         'de']:
        a = num(5)
        if a is not None and a * 2 < len(VALUE_WORDS):
            return {'text': 'el doble de %s es %s' % (words[5],
                                                      VALUE_WORDS[a * 2]),
                    'meta': 'razonamiento: %d x 2 = %d' % (a, a * 2)}
    if len(words) >= 6 and words[0] == 'que' and words[1] == 'es' and \
            words[2] in ('mayor', 'menor') and words[4] == 'o':
        a, b = num(3), num(5)
        if a is not None and b is not None and a != b:
            win = max(a, b) if words[2] == 'mayor' else min(a, b)
            lose = min(a, b) if words[2] == 'mayor' else max(a, b)
            return {'text': '%s es %s que %s' % (VALUE_WORDS[win], words[2],
                                                 VALUE_WORDS[lose]),
                    'meta': 'razonamiento: comparo %d y %d' % (a, b)}
    return None


def memory_answer(words, memory):
    if len(words) >= 3 and words[0] == 'me' and words[1] == 'llamo':
        memory['name'] = words[2]
        return {'text': 'mucho gusto %s amigo' % words[2],
                'meta': 'memoria: guarde tu nombre'}
    phrase = ' '.join(words)
    if phrase == 'como me llamo':
        if memory['name']:
            return {'text': 'te llamas %s amigo' % memory['name'],
                    'meta': 'memoria corta'}
        return {'text': 'no se tu nombre dime me llamo y tu nombre',
                'meta': 'memoria vacia'}
    if phrase in ('cual es mi favorito', 'que me gusta'):
        if memory['favorite']:
            return {'text': 'te gusta %s amigo' % memory['favorite'],
                    'meta': 'memoria corta'}
        return {'text': 'no se dime que te gusta amigo',
                'meta': 'memoria vacia'}
    return None


def context_answer(words, memory):
    phrase = ' '.join(words)
    topic = memory['last_topic']
    if phrase in ('de que hablamos', 'de que', 'de que estamos hablando',
                  'que tema es'):
        if not topic:
            return {'text': 'hablamos de muchas cosas amigo elige un tema',
                    'meta': 'contexto: todavia sin tema'}
        return {'text': 'hablamos de %s amigo' % topic,
                'meta': 'contexto: tema actual ' + topic}
    if phrase in ('que dijiste', 'repite eso', 'puedes repetir', 'repite',
                  'como dijiste'):
        if not memory['last_sofia']:
            return {'text': 'que hablamos amigo',
                    'meta': 'contexto: sin frase anterior'}
        return {'text': 'dije ' + memory['last_sofia'],
                'meta': 'contexto: repito lo que dije'}
    if phrase in ('y eso', 'que quieres decir',
                  'que quieres decir con eso', 'no entendi',
                  'no entiendo eso'):
        if not topic and not memory['last_sofia']:
            return None
        text = ('quiero decir que hablamos de %s amigo' % topic if topic
                else 'quiero decir que ' + memory['last_sofia'])
        return {'text': text, 'meta': 'contexto: aclaro lo anterior'}
    if phrase in ('sigue', 'sigue hablando', 'cuentame mas', 'y luego',
                  'y entonces', 'que paso despues'):
        if not topic:
            return None
        return {'text': 'claro seguimos con %s cuentame tu amigo' % topic,
                'meta': 'contexto: sigo el tema ' + topic}
    if phrase in ('porque', 'por que'):
        if not topic:
            return None
        return {'text': 'porque me gusta hablar de %s amigo' % topic,
                'meta': 'contexto: tema actual ' + topic}
    if phrase == 'que':
        return {'text': 'que paso amigo dime',
                'meta': 'contexto: pregunta corta'}
    if phrase == 'como':
        return {'text': 'como que amigo dime otra vez',
                'meta': 'contexto: pregunta corta'}
    return None


SOFIA = Sofia(BIN_PATH)
SESSIONS = {}
SESSIONS_LOCK = threading.Lock()


def chat(text, session_id='default'):
    with SESSIONS_LOCK:
        if len(SESSIONS) > 1000:
            SESSIONS.clear()
        memory = SESSIONS.setdefault(str(session_id or 'default'),
                                     new_memory())
    words, corrections = SOFIA.recognize(SOFIA.normalize_raw(text))
    stored_favorite = False
    if len(words) >= 3 and words[0] == 'me' and words[1] == 'gusta':
        memory['favorite'] = ' '.join(words[2:])
        stored_favorite = True
    topic_from_user = detect_topic(words)
    if topic_from_user:
        memory['last_topic'] = topic_from_user
    special = (reasoning_answer(words) or memory_answer(words, memory) or
               context_answer(words, memory))
    result = {'reconocido': ' '.join(words), 'correcciones': corrections}
    if special:
        answer = special['text']
        result['meta'] = special['meta']
        result['confianza'] = 1.0
    else:
        r = SOFIA.infer(words)
        answer = r['text']
        if r['confidence'] < 0.35:
            answer = ('no te entendi bien amigo quieres hablar de animales '
                      'comida o jugar')
        result.update({
            'meta': 'red neuronal', 'confianza': round(r['confidence'], 4),
            'intencion': r['intent'], 'emocion': r['emotion'],
            'atencion_en': r['focus_word'], 'tokens': r['ids'],
            'tokens_respuesta': r['out_ids'],
            'siguiente_palabra': [
                {'palabra': n['word'], 'prob': round(n['prob'], 4)}
                for n in r['next']],
        })
    if stored_favorite:
        result['meta'] += ' · memoria: guarde tu favorito'
    result['tema'] = memory['last_topic']
    memory['last_user'] = ' '.join(words)
    memory['last_sofia'] = answer
    memory['turns'] += 1
    topic_from_answer = detect_topic(answer.split(' '))
    if topic_from_answer and not topic_from_user:
        memory['last_topic'] = topic_from_answer
        result['tema'] = memory['last_topic']
    result['respuesta'] = answer[:1].upper() + answer[1:]
    return result


CHAT_HTML = """<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sofia IA API</title><style>
body{font-family:system-ui,sans-serif;background:#0f1226;color:#eef0ff;
margin:0;padding:16px}.app{max-width:680px;margin:auto}
#chat{display:flex;flex-direction:column;gap:10px;min-height:50vh}
.msg{padding:11px 14px;border-radius:18px;max-width:85%}
.user{align-self:flex-end;background:#6d28d9}.sofia{align-self:flex-start;
background:rgba(255,255,255,.12)}form{display:flex;gap:8px;margin-top:12px}
input{flex:1;padding:13px;border-radius:14px;border:1px solid #555;
background:#0006;color:#fff;font-size:16px}button{padding:0 18px;border:0;
border-radius:14px;background:#0891b2;color:#fff;font-weight:800}
small{color:#aab0dd}</style></head><body><main class="app">
<h1>Sofia IA</h1><p><small>API publica · prueba: que cuentas / de que
hablamos</small></p><div id="chat"></div>
<form id="f"><input id="i" placeholder="Escribele a Sofia" autocomplete="off">
<button>Enviar</button></form></main><script>
const sid='web-'+Math.random().toString(36).slice(2);
const chat=document.getElementById('chat');
function add(who,text){const d=document.createElement('div');
d.className='msg '+who;d.textContent=text;chat.appendChild(d);
window.scrollTo(0,document.body.scrollHeight);}
add('sofia','Hola amigo como estas');
document.getElementById('f').addEventListener('submit',async e=>{
e.preventDefault();const input=document.getElementById('i');
const text=input.value.trim();if(!text)return;input.value='';
add('user',text);
try{const r=await fetch('/chat',{method:'POST',
headers:{'Content-Type':'application/json'},
body:JSON.stringify({mensaje:text,session_id:sid})});
const data=await r.json();add('sofia',data.respuesta);}
catch(err){add('sofia','No pude conectar con mi API');}
});</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write('%s - %s\n' % (self.address_string(), fmt % args))

    def send_bytes(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj, status=200):
        self.send_bytes(json.dumps(obj, ensure_ascii=False).encode('utf-8'),
                        'application/json; charset=utf-8', status)

    def do_OPTIONS(self):
        self.send_bytes(b'', 'text/plain')

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == '/':
            self.send_bytes(CHAT_HTML.encode('utf-8'),
                            'text/html; charset=utf-8')
        elif parsed.path == '/health':
            self.send_json({'ok': True, 'tokens': SOFIA.vocab_size,
                            'neuronas': SOFIA.H, 'pesos': SOFIA.param_count,
                            'crc_ok': SOFIA.crc_ok})
        elif parsed.path == '/info':
            self.send_json(SOFIA.metadata)
        elif parsed.path == '/IA.bin':
            with open(BIN_PATH, 'rb') as f:
                self.send_bytes(f.read(), 'application/octet-stream')
        elif parsed.path == '/chat':
            qs = parse_qs(parsed.query)
            mensaje = (qs.get('mensaje') or qs.get('text') or [''])[0]
            session = (qs.get('session_id') or ['default'])[0]
            if not mensaje.strip():
                self.send_json({'error': 'falta mensaje'}, 400)
            else:
                self.send_json(chat(mensaje, session))
        else:
            self.send_json({'error': 'ruta no encontrada',
                            'rutas': ['/', '/health', '/info', '/IA.bin',
                                      '/chat']}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != '/chat':
            self.send_json({'error': 'ruta no encontrada'}, 404)
            return
        length = min(int(self.headers.get('Content-Length') or 0), 10000)
        raw = self.rfile.read(length) if length else b'{}'
        try:
            data = json.loads(raw.decode('utf-8'))
        except Exception:
            self.send_json({'error': 'JSON invalido'}, 400)
            return
        mensaje = data.get('mensaje') or data.get('text') or \
            data.get('message') or ''
        if not str(mensaje).strip():
            self.send_json({'error': 'falta mensaje'}, 400)
            return
        self.send_json(chat(str(mensaje), data.get('session_id', 'default')))


if __name__ == '__main__':
    port = int(os.environ.get('PORT', '7860'))
    print('Sofia IA API lista en puerto %d · %d tokens · %d neuronas · '
          '%d pesos' % (port, SOFIA.vocab_size, SOFIA.H, SOFIA.param_count),
          flush=True)
    ThreadingHTTPServer(('0.0.0.0', port), Handler).serve_forever()
