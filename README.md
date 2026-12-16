# Deriv Even/Odd AI

Aplicação web mobile-first para analisar dígitos pares/ímpares na Deriv. Inclui feed de ticks, previsão probabilística adaptativa, avaliação fora da amostra, aprendizado online por feedback e execução automática **somente em conta demo**.

## O que está incluído

- Ativos sintéticos R_10, R_25, R_50, R_75 e R_100.
- Leitura do último dígito usando `pip_size` retornado pela Deriv.
- Histórico inicial de até 1.000 ticks e assinatura em tempo real.
- Modelo logístico online: prevê o próximo resultado, compara com o tick real seguinte e atualiza os pesos pelo erro observado.
- Métricas: acerto histórico, acerto recente, Brier Score, quantidade de pares e ímpares.
- Aprendizado separado por ativo, guardado no `localStorage` deste navegador.
- Sinais disponíveis via WebSocket público, sem autenticação.
- Compras `DIGITEVEN`/`DIGITODD` opcionais em conta demo, após consultar a proposta e comparar a probabilidade estimada com o ponto de equilíbrio do pagamento.
- Uma posição por vez, sem martingale, limite de operações, limite de perda e pausa após três perdas consecutivas.
- Backend de autenticação solicita OTP pela API REST atual da Deriv e rejeita qualquer URL de conta real.

## Limites importantes

O bot não consegue garantir acertos nem lucro. Os dígitos podem comportar-se como uma sequência aleatória; em tal caso, o feedback tende a fazer o modelo aproximar-se de 50%, não de uma previsão infalível. A frequência passada, sequências e padrões aparentes não provam que o próximo dígito seja previsível. O filtro de valor esperado reduz operações sem vantagem estimada, mas não elimina risco, latência, mudanças de distribuição ou erros de execução.

A versão entregue tem conta real bloqueada. Não remova essa barreira para usar saldo real sem uma revisão independente do código, dos testes e dos riscos.

## Rodar localmente

Requer Python 3.10 ou superior. O arquivo `.python-version` fixa Python 3.13 no Render para manter um runtime estável.

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Abra `http://localhost:8000` no navegador do celular/computador. Para acessar pelo celular na mesma rede, use o IP local do computador no lugar de `localhost`.

## Publicar no Render usando GitHub

1. Extraia o ZIP. Envie os arquivos que estão dentro da pasta `deriv_evenodd_ai` para a raiz do repositório GitHub (não deixe `render.yaml` dentro de uma subpasta). Preserve a pasta `static`.
2. No Render, escolha **New + → Blueprint** e conecte esse repositório.
3. O Render encontra `render.yaml` e cria o serviço web. Aguarde a publicação e abra a URL `onrender.com` no navegador do Android.
4. No Chrome, use **⋮ → Adicionar à tela inicial** para criar um atalho semelhante a um aplicativo.

O plano gratuito pode suspender o serviço quando ocioso; nesse caso, a primeira abertura pode demorar e o WebSocket precisará ser conectado novamente.

## Configurar a API Deriv

1. Entre em `https://developers.deriv.com/`.
2. Registre uma aplicação e gere um Personal Access Token compatível com ela.
3. Dê ao token a permissão `trade`.
4. Na tela do bot, abra **Conectar conta demo**, informe App ID e PAT, e toque em **Carregar contas demo**.
5. Escolha a conta demo e conecte. A senha da Deriv não é solicitada.

Use uma conta demonstração. Nunca envie sua senha da Deriv para este aplicativo. O PAT é enviado ao backend via HTTPS apenas para listar suas contas e solicitar um OTP; ele não é gravado em arquivo, banco de dados ou localStorage pelo projeto. O OTP é de uso único e fica apenas em memória no navegador durante a conexão.

## Observações de API

A implementação utiliza os endpoints atuais documentados pela Deriv:

- `GET /trading/v1/options/accounts`
- `POST /trading/v1/options/accounts/{accountId}/otp`
- `wss://api.derivws.com/trading/v1/options/ws/demo?otp=...`
- WebSocket `ticks_history`, `ticks`, `proposal`, `buy` e `proposal_open_contract`

A resposta de conta demo é validada no servidor antes de o endereço WebSocket ser entregue ao navegador. O servidor rejeita endpoints diferentes de `/trading/v1/options/ws/demo`.
