CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS sensors (
    sensor_id varchar(10) PRIMARY KEY,
    grid_row smallint NOT NULL CHECK (grid_row >= 1),
    grid_column smallint NOT NULL CHECK (grid_column >= 1),
    x_m double precision NOT NULL CHECK (x_m >= 0),
    y_m double precision NOT NULL CHECK (y_m >= 0),
    location geography(Point, 4326) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (grid_row, grid_column)
);

CREATE TABLE IF NOT EXISTS simulation_scenarios (
    scenario_id uuid PRIMARY KEY,
    started_at timestamptz NOT NULL,
    source_x_m double precision NOT NULL,
    source_y_m double precision NOT NULL,
    source_location geography(Point, 4326) NOT NULL,
    source_intensity double precision NOT NULL CHECK (source_intensity > 0),
    wind_speed_m_s double precision NOT NULL CHECK (wind_speed_m_s >= 0),
    wind_direction_deg double precision NOT NULL CHECK (wind_direction_deg >= 0 AND wind_direction_deg < 360),
    wind_direction_sin double precision NOT NULL CHECK (wind_direction_sin BETWEEN -1 AND 1),
    wind_direction_cos double precision NOT NULL CHECK (wind_direction_cos BETWEEN -1 AND 1),
    temperature_c double precision NOT NULL,
    humidity_pct double precision NOT NULL CHECK (humidity_pct BETWEEN 0 AND 100),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS measurements (
    measurement_id bigserial PRIMARY KEY,
    observed_at timestamptz NOT NULL,
    received_at timestamptz NOT NULL DEFAULT now(),
    sensor_id varchar(10) NOT NULL REFERENCES sensors(sensor_id),
    scenario_id uuid NOT NULL REFERENCES simulation_scenarios(scenario_id),
    pm25_ug_m3 double precision NOT NULL CHECK (pm25_ug_m3 >= 0),
    temperature_c double precision NOT NULL,
    humidity_pct double precision NOT NULL CHECK (humidity_pct BETWEEN 0 AND 100),
    wind_speed_m_s double precision NOT NULL CHECK (wind_speed_m_s >= 0),
    wind_direction_deg double precision NOT NULL CHECK (wind_direction_deg >= 0 AND wind_direction_deg < 360),
    wind_direction_sin double precision NOT NULL CHECK (wind_direction_sin BETWEEN -1 AND 1),
    wind_direction_cos double precision NOT NULL CHECK (wind_direction_cos BETWEEN -1 AND 1),
    location geography(Point, 4326) NOT NULL,
    UNIQUE (sensor_id, scenario_id, observed_at)
);

CREATE INDEX IF NOT EXISTS idx_measurements_observed_at
    ON measurements (observed_at DESC);

CREATE INDEX IF NOT EXISTS idx_measurements_sensor_time
    ON measurements (sensor_id, observed_at DESC);

CREATE INDEX IF NOT EXISTS idx_measurements_location
    ON measurements USING gist (location);

CREATE INDEX IF NOT EXISTS idx_scenarios_source_location
    ON simulation_scenarios USING gist (source_location);
