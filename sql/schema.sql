-- Schema do banco (PostgreSQL / Supabase), igual ao que está em produção.
-- Para recriar: rode este arquivo no SQL Editor do Supabase e depois
-- carregue o histórico com scripts/backfill_sales_history.py.

-- Histórico real de vendas por loja, item e dia
CREATE TABLE sales_history (
  store     int              NOT NULL,
  item      int              NOT NULL,
  sale_date date             NOT NULL,
  sale      double precision NOT NULL,
  CONSTRAINT pk_sid_h PRIMARY KEY (store, item, sale_date)
);

-- Últimos dias de uma série, do mais recente para o mais antigo (consulta da API).
-- Observação: é redundante com pk_sid_h, que o PostgreSQL também consegue ler de trás
-- para frente. Está aqui porque existe no banco de produção.
CREATE INDEX idx_sales_history_series_date
  ON sales_history (store, item, sale_date DESC);

-- Previsões geradas. actual_sales é preenchido depois que o dia acontece.
CREATE TABLE store_pred (
  store           int              NOT NULL,
  item            int              NOT NULL,
  forecast_date   date             NOT NULL,
  actual_sales    double precision,
  predicted_sales double precision NOT NULL,
  created_at      timestamp        DEFAULT now(),
  CONSTRAINT pk_sid PRIMARY KEY (store, item, forecast_date)
);

-- "Relógio" da simulação: uma única linha com o último dia de venda conhecido
CREATE TABLE sim_state (
  id             smallint PRIMARY KEY DEFAULT 1 CHECK (id = 1),
  simulated_date date     NOT NULL
);

-- Quando actual_sales é preenchido, copia a venda real para sales_history.
-- ON CONFLICT: reprocessar o mesmo dia atualiza a linha em vez de duplicar.
CREATE OR REPLACE FUNCTION sync_actual_sales()
RETURNS TRIGGER AS $$
BEGIN
  IF NEW.actual_sales IS NOT NULL THEN
    INSERT INTO sales_history (store, item, sale_date, sale)
    VALUES (NEW.store, NEW.item, NEW.forecast_date, NEW.actual_sales)
    ON CONFLICT (store, item, sale_date)
    DO UPDATE SET sale = EXCLUDED.sale;
  END IF;
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Só em UPDATE: a automação insere a previsão e depois preenche actual_sales
CREATE TRIGGER trg_sync_actual_sales
AFTER UPDATE ON store_pred
FOR EACH ROW
EXECUTE FUNCTION sync_actual_sales();

-- RLS ligado e sem políticas: bloqueia o acesso pela API pública do Supabase.
-- A aplicação conecta direto no PostgreSQL como dona das tabelas.
ALTER TABLE sales_history ENABLE ROW LEVEL SECURITY;
ALTER TABLE store_pred ENABLE ROW LEVEL SECURITY;
ALTER TABLE sim_state ENABLE ROW LEVEL SECURITY;

-- Estado inicial da simulação: o dataset termina em 31/12/2017
INSERT INTO sim_state (id, simulated_date) VALUES (1, '2017-12-31');
