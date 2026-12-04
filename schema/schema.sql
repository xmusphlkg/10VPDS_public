PRAGMA foreign_keys = ON;

-- =============================================================================
-- 1. DIMENSIONS & GEOGRAPHY (维度与空间库)
-- =============================================================================

CREATE TABLE dim_province (
    adcode                  TEXT PRIMARY KEY,
    location                TEXT NOT NULL UNIQUE,
    location_cn             TEXT NOT NULL UNIQUE,
    scope                   TEXT NOT NULL CHECK (scope IN ('national', 'province')),
    region                  TEXT,
    region_code             TEXT,
    analysis_geography      TEXT,
    population_latitude_2010  REAL,
    population_longitude_2010 REAL
);

CREATE TABLE dim_disease (
    disease                 TEXT PRIMARY KEY,
    disease_cn              TEXT NOT NULL UNIQUE,
    controlled_term         TEXT NOT NULL,
    incidence_available     TEXT NOT NULL,
    phsdc_disease_id        INTEGER NOT NULL UNIQUE,
    vaccine_indicator_join  TEXT,
    join_note               TEXT
);

CREATE TABLE dim_age_group (
    age_group               TEXT PRIMARY KEY,
    age_group_order         INTEGER NOT NULL UNIQUE,
    age_lower               INTEGER,
    age_upper               INTEGER,
    age_group_raw           TEXT NOT NULL,
    is_age_total            INTEGER NOT NULL CHECK (is_age_total IN (0, 1))
);

CREATE TABLE dim_province_neighbor (
    source_adcode           TEXT NOT NULL REFERENCES dim_province(adcode),
    target_adcode           TEXT NOT NULL REFERENCES dim_province(adcode),
    is_cross_strait         INTEGER NOT NULL CHECK (is_cross_strait IN (0, 1)),
    PRIMARY KEY (source_adcode, target_adcode)
);

-- =============================================================================
-- 2. CASE SURVEILLANCE LIBRARY (病例库)
-- =============================================================================

CREATE TABLE case_province_month (
    adcode                  TEXT NOT NULL REFERENCES dim_province(adcode),
    disease                 TEXT NOT NULL REFERENCES dim_disease(disease),
    year                    INTEGER NOT NULL,
    month                   INTEGER NOT NULL CHECK (month BETWEEN 1 AND 12),
    scope                   TEXT NOT NULL CHECK (scope IN ('national', 'province')),
    cases_strict            INTEGER,
    status_strict           TEXT NOT NULL,
    cases_augmented         INTEGER,
    status_augmented        TEXT NOT NULL,
    source_version          TEXT NOT NULL,
    date_basis              TEXT NOT NULL,
    PRIMARY KEY (adcode, disease, year, month)
);

CREATE TABLE case_province_year (
    adcode                      TEXT NOT NULL REFERENCES dim_province(adcode),
    disease                     TEXT NOT NULL REFERENCES dim_disease(disease),
    year                        INTEGER NOT NULL,
    source_month_rows           INTEGER NOT NULL,
    annual_boundary_review      TEXT,
    strict_observed_months      INTEGER NOT NULL,
    augmented_imputed_months    INTEGER NOT NULL,
    cases_strict                INTEGER,
    prior5_rate_strict_per_100k REAL,
    cases_augmented             INTEGER,
    prior5_rate_augmented_per_100k REAL,
    PRIMARY KEY (adcode, disease, year)
);

CREATE TABLE case_national_age_year (
    adcode                  TEXT NOT NULL REFERENCES dim_province(adcode),
    disease                 TEXT NOT NULL REFERENCES dim_disease(disease),
    year                    INTEGER NOT NULL,
    age_group               TEXT NOT NULL REFERENCES dim_age_group(age_group),
    age_group_order         INTEGER NOT NULL,
    is_age_total            INTEGER NOT NULL CHECK (is_age_total IN (0, 1)),
    cases                   INTEGER NOT NULL CHECK (cases >= 0),
    deaths                  INTEGER NOT NULL CHECK (deaths >= 0),
    incidence_per_100k      REAL,
    mortality_per_100k      REAL,
    value_status            TEXT NOT NULL,
    date_basis              TEXT NOT NULL,
    source_version          TEXT NOT NULL,
    source_file             TEXT NOT NULL,
    PRIMARY KEY (disease, year, age_group)
);

CREATE TABLE case_national_age_sex_year (
    adcode                  TEXT NOT NULL REFERENCES dim_province(adcode),
    disease                 TEXT NOT NULL REFERENCES dim_disease(disease),
    year                    INTEGER NOT NULL,
    age_group               TEXT NOT NULL REFERENCES dim_age_group(age_group),
    age_group_order         INTEGER NOT NULL,
    is_age_total            INTEGER NOT NULL CHECK (is_age_total IN (0, 1)),
    sex                     TEXT NOT NULL CHECK (sex IN ('all', 'male', 'female')),
    is_sex_total            INTEGER NOT NULL CHECK (is_sex_total IN (0, 1)),
    cases                   INTEGER NOT NULL CHECK (cases >= 0),
    deaths                  INTEGER NOT NULL CHECK (deaths >= 0),
    date_basis              TEXT NOT NULL,
    source_version          TEXT NOT NULL,
    source_file             TEXT NOT NULL,
    PRIMARY KEY (disease, year, age_group, sex)
);

-- =============================================================================
-- 3. DEMOGRAPHY, SOCIOECONOMIC & MOBILITY LIBRARY (人口、社会经济与流动库)
-- =============================================================================

CREATE TABLE cov_national_year (
    year                    INTEGER PRIMARY KEY,
    population_july1_persons INTEGER,
    births_persons          INTEGER,
    birth_rate_per_1000     REAL,
    wpp_status              TEXT,
    national_mcv1_fraction  REAL,
    national_dtpcv3_fraction REAL
);

CREATE TABLE cov_province_year (
    adcode                              TEXT NOT NULL REFERENCES dim_province(adcode),
    year                                INTEGER NOT NULL,
    population_year_end_persons         INTEGER,
    population_average_10000            REAL,
    population_status                   TEXT,
    population_basis                    TEXT,
    population_administrative_boundary  TEXT,
    birth_rate_official_per_1000        REAL,
    birth_rate_research_per_1000        REAL,
    birth_rate_research_grade           TEXT,
    birth_rate_research_5y_per_1000     REAL,
    national_mcv1_fraction              REAL,
    national_dtpcv3_fraction            REAL,
    urban_share_pct                     REAL,
    urban_share_source                  TEXT,
    urban_share_nbs_database_pct        REAL,
    population_latitude_2010            REAL,
    census_urban_share_pct              REAL,
    census_urban_reference_date         TEXT,
    census_urban_boundary               TEXT,
    annual_boundary_review              TEXT,
    hukou_in_stock_persons              INTEGER,
    hukou_out_stock_persons             INTEGER,
    hukou_net_stock_persons             INTEGER,
    pig_stock_heads                     REAL,
    primary_students_persons            REAL,
    junior_students_persons             REAL,
    regular_junior_students_persons     REAL,
    junior_definition                   TEXT,
    school_share_pct                    REAL,
    stringency_mean                     REAL,
    stringency_days                     INTEGER,
    school_closing_mean                 REAL,
    school_closing_days                 INTEGER,
    school_required_days                INTEGER,
    era5_temperature_mean_c             REAL,
    era5_temperature_range_c            REAL,
    era5_specific_humidity_range_gkg    REAL,
    era5_precipitation_may_sep_mm       REAL,
    era5_temperature_may_jun_c          REAL,
    era5_threshold_18c_doy              REAL,
    era5_threshold_18c_status           TEXT,
    era5_threshold_18c_lower_month      INTEGER,
    era5_threshold_18c_upper_month      INTEGER,
    era5_threshold_20c_doy              REAL,
    era5_threshold_20c_status           TEXT,
    era5_threshold_20c_lower_month      INTEGER,
    era5_threshold_20c_upper_month      INTEGER,
    era5_threshold_22c_doy              REAL,
    era5_threshold_22c_status           TEXT,
    era5_threshold_22c_lower_month      INTEGER,
    era5_threshold_22c_upper_month      INTEGER,
    PRIMARY KEY (adcode, year)
);

CREATE TABLE mobility_census_od (
    year                    INTEGER NOT NULL,
    hukou_adcode            TEXT NOT NULL REFERENCES dim_province(adcode),
    residence_adcode        TEXT NOT NULL REFERENCES dim_province(adcode),
    persons                 INTEGER NOT NULL,
    male                    INTEGER NOT NULL,
    female                  INTEGER NOT NULL,
    structural_diagonal     INTEGER NOT NULL CHECK (structural_diagonal IN (0, 1)),
    PRIMARY KEY (year, hukou_adcode, residence_adcode)
);

CREATE TABLE demography_wpp2024_scenarios (
    variant                 TEXT NOT NULL,
    year                    INTEGER NOT NULL,
    period_type             TEXT NOT NULL CHECK (period_type IN ('estimate', 'projection')),
    pop_jan1_persons        INTEGER,
    pop_july1_persons       INTEGER,
    pop_male_july1_persons  INTEGER,
    pop_female_july1_persons INTEGER,
    births_persons          INTEGER,
    deaths_persons          INTEGER,
    cbr_per_1000            REAL,
    tfr                     REAL,
    median_age_years        REAL,
    life_expectancy_birth   REAL,
    net_migration_persons   INTEGER,
    PRIMARY KEY (variant, year)
);

CREATE TABLE demography_wpp2024_single_age (
    year                    INTEGER NOT NULL,
    period_type             TEXT NOT NULL CHECK (period_type IN ('estimate', 'projection')),
    age                     INTEGER NOT NULL,
    age_label               TEXT NOT NULL,
    pop_total_persons       INTEGER NOT NULL,
    pop_male_persons        INTEGER NOT NULL,
    pop_female_persons      INTEGER NOT NULL,
    PRIMARY KEY (year, age)
);

CREATE TABLE demography_wpp2024_surveillance_age (
    year                    INTEGER NOT NULL,
    period_type             TEXT NOT NULL CHECK (period_type IN ('estimate', 'projection')),
    age_group               TEXT NOT NULL REFERENCES dim_age_group(age_group),
    age_group_order         INTEGER NOT NULL,
    is_age_total            INTEGER NOT NULL CHECK (is_age_total IN (0, 1)),
    pop_total_persons       INTEGER NOT NULL,
    pop_male_persons        INTEGER NOT NULL,
    pop_female_persons      INTEGER NOT NULL,
    pop_share               REAL,
    PRIMARY KEY (year, age_group)
);

CREATE TABLE contact_matrix_china_prem2021 (
    setting                 TEXT NOT NULL CHECK (setting IN ('overall', 'urban', 'rural')),
    location_contact        TEXT NOT NULL CHECK (location_contact IN ('all', 'home', 'school', 'work', 'others')),
    age_contactor           TEXT NOT NULL,
    age_contactor_order     INTEGER NOT NULL,
    age_contactee           TEXT NOT NULL,
    age_contactee_order     INTEGER NOT NULL,
    mean_contacts           REAL NOT NULL,
    PRIMARY KEY (setting, location_contact, age_contactor, age_contactee)
);

-- =============================================================================
-- 4. CLIMATE & POPULATION WEIGHT LIBRARY (气候与人口权重库)
-- =============================================================================

CREATE TABLE cov_province_month (
    adcode                      TEXT NOT NULL REFERENCES dim_province(adcode),
    year                        INTEGER NOT NULL,
    month                       INTEGER NOT NULL CHECK (month BETWEEN 1 AND 12),
    weight_year                 INTEGER NOT NULL,
    climate_weight_coverage     REAL,
    temperature_c               REAL,
    dewpoint_c                  REAL,
    pressure_hpa                REAL,
    specific_humidity_gkg       REAL,
    precipitation_mm            REAL,
    winter_scheduled_fraction   REAL,
    winter_share_of_break       REAL,
    summer_scheduled_fraction   REAL,
    summer_share_of_break       REAL,
    winter_proxy_fraction       REAL,
    summer_proxy_fraction       REAL,
    stringency_mean             REAL,
    stringency_valid_days       INTEGER,
    school_closing_mean         REAL,
    school_closing_valid_days   INTEGER,
    PRIMARY KEY (adcode, year, month)
);

CREATE TABLE climate_weight_centroids (
    weight_year             INTEGER NOT NULL,
    adcode                  TEXT NOT NULL REFERENCES dim_province(adcode),
    assigned_population     REAL NOT NULL,
    grid_cells              INTEGER NOT NULL,
    population_latitude     REAL NOT NULL,
    population_longitude    REAL NOT NULL,
    PRIMARY KEY (weight_year, adcode)
);

-- =============================================================================
-- 5. IMMUNIZATION, POLICY & CALENDAR LIBRARY (免疫规划、政策与校历库)
-- =============================================================================

CREATE TABLE immunization_program_events (
    event_id                TEXT PRIMARY KEY,
    event_date              TEXT,
    date_precision          TEXT,
    event_end_date          TEXT,
    event_type              TEXT,
    disease                 TEXT,
    vaccine_or_program      TEXT,
    scope                   TEXT,
    geography               TEXT,
    event_description       TEXT,
    value_status            TEXT,
    source_version          TEXT,
    source_file             TEXT,
    source_title            TEXT,
    page_or_table           TEXT,
    source_url              TEXT,
    evidence_quote_zh       TEXT,
    quality_flag            TEXT,
    notes                   TEXT
);

CREATE TABLE immunization_vaccine_introduction (
    event_id                TEXT PRIMARY KEY,
    year                    INTEGER,
    date_precision          TEXT,
    scope                   TEXT,
    event_type              TEXT,
    vaccine_code            TEXT,
    vaccine_description     TEXT,
    implementation_extent   TEXT,
    previous_source_status  TEXT,
    new_source_status       TEXT,
    value_status            TEXT,
    source_version          TEXT,
    source_file             TEXT,
    quality_flag            TEXT
);

CREATE TABLE immunization_epi_start (
    event_id                TEXT PRIMARY KEY,
    year                    INTEGER,
    date_precision          TEXT,
    scope                   TEXT,
    event_type              TEXT,
    disease                 TEXT NOT NULL REFERENCES dim_disease(disease),
    disease_raw             TEXT NOT NULL,
    value_status            TEXT,
    source_version          TEXT,
    source_file             TEXT,
    source_row              INTEGER,
    analysis_role           TEXT,
    quality_flag            TEXT,
    notes                   TEXT
);

CREATE TABLE immunization_wuenic_national (
    year                    INTEGER NOT NULL,
    antigen_indicator       TEXT NOT NULL,
    coverage_fraction       REAL NOT NULL CHECK (coverage_fraction BETWEEN 0 AND 1),
    coverage_pct            REAL NOT NULL,
    source_version          TEXT,
    PRIMARY KEY (year, antigen_indicator)
);

CREATE TABLE policy_daily_2020_2022 (
    adcode                  TEXT NOT NULL REFERENCES dim_province(adcode),
    date                    TEXT NOT NULL,
    region_code             TEXT,
    stringency              REAL,
    school_closing          REAL,
    school_general_flag     REAL,
    PRIMARY KEY (adcode, date)
);

CREATE TABLE calendar_lunar_new_year (
    year                    INTEGER PRIMARY KEY,
    lunar_new_year          TEXT NOT NULL,
    hko_table               TEXT
);

-- =============================================================================
-- 6. AUDIT, COVERAGE & METADATA LIBRARY (质控与元数据库)
-- =============================================================================

CREATE TABLE audit_paired_input_coverage (
    first_year                      INTEGER NOT NULL,
    last_year                       INTEGER NOT NULL,
    version                         TEXT NOT NULL,
    minimum_cases                   INTEGER NOT NULL,
    stage                           TEXT NOT NULL,
    province_years                  INTEGER NOT NULL,
    provinces                       INTEGER NOT NULL,
    province_years_after_singletons INTEGER NOT NULL,
    provinces_after_singletons      INTEGER NOT NULL,
    PRIMARY KEY (first_year, last_year, version, minimum_cases, stage)
);

CREATE TABLE audit_covariate_coverage_by_year (
    field                   TEXT NOT NULL,
    year                    INTEGER NOT NULL,
    input_level             TEXT NOT NULL,
    available_provinces     INTEGER NOT NULL,
    expected_provinces      INTEGER NOT NULL,
    PRIMARY KEY (field, year)
);

CREATE TABLE audit_reconciliation (
    period_group                TEXT NOT NULL,
    disease                     TEXT NOT NULL REFERENCES dim_disease(disease),
    year                        INTEGER NOT NULL,
    age_total_cases             INTEGER NOT NULL,
    age_total_deaths            INTEGER NOT NULL,
    monthly_national_cases      INTEGER NOT NULL,
    cases_diff_age_minus_monthly INTEGER NOT NULL,
    cases_pct_diff              REAL,
    notes                       TEXT,
    PRIMARY KEY (period_group, disease, year)
);

CREATE TABLE db_metadata (
    table_name              TEXT PRIMARY KEY,
    library_domain          TEXT NOT NULL,
    object_type             TEXT NOT NULL,
    row_count               INTEGER NOT NULL,
    year_min                INTEGER,
    year_max                INTEGER,
    primary_key             TEXT,
    source_file             TEXT,
    source_sha256           TEXT,
    built_at_utc            TEXT NOT NULL,
    description             TEXT NOT NULL
);

-- =============================================================================
-- INDEXES FOR FAST ANALYTICAL QUERIES
-- =============================================================================

CREATE INDEX idx_case_pm_disease_year ON case_province_month (disease, year, month);
CREATE INDEX idx_case_pm_scope_disease ON case_province_month (scope, disease, year);
CREATE INDEX idx_case_py_disease_year ON case_province_year (disease, year);
CREATE INDEX idx_case_age_year_disease ON case_national_age_year (year, disease);
CREATE INDEX idx_case_age_strata ON case_national_age_year (disease, year, is_age_total);
CREATE INDEX idx_case_age_sex_strata ON case_national_age_sex_year (disease, year, is_age_total, is_sex_total);
CREATE INDEX idx_cov_pm_year_month ON cov_province_month (year, month);
CREATE INDEX idx_cov_py_year ON cov_province_year (year);
CREATE INDEX idx_policy_daily_date ON policy_daily_2020_2022 (date);

-- =============================================================================
-- ANALYTICAL VIEWS (便捷分析视图)
-- =============================================================================

CREATE VIEW v_case_province_month AS
SELECT
    c.adcode,
    p.location,
    p.location_cn,
    p.region,
    p.region_code,
    p.population_latitude_2010,
    c.disease,
    d.disease_cn,
    c.year,
    c.month,
    c.cases_strict,
    c.status_strict,
    c.cases_augmented,
    c.status_augmented,
    c.source_version,
    c.date_basis
FROM case_province_month c
JOIN dim_province p ON c.adcode = p.adcode
JOIN dim_disease d ON c.disease = d.disease
WHERE c.scope = 'province';

CREATE VIEW v_case_national_month AS
SELECT
    c.disease,
    d.disease_cn,
    c.year,
    c.month,
    c.cases_strict,
    c.status_strict,
    c.cases_augmented,
    c.status_augmented,
    c.source_version,
    c.date_basis
FROM case_province_month c
JOIN dim_disease d ON c.disease = d.disease
WHERE c.scope = 'national';

CREATE VIEW v_case_province_month_panel AS
SELECT
    c.adcode,
    p.location,
    p.location_cn,
    p.region_code,
    p.population_latitude_2010,
    c.disease,
    c.year,
    c.month,
    c.cases_strict,
    c.status_strict,
    c.cases_augmented,
    c.status_augmented,
    c.source_version,
    m.temperature_c,
    m.dewpoint_c,
    m.pressure_hpa,
    m.specific_humidity_gkg,
    m.precipitation_mm,
    m.winter_scheduled_fraction,
    m.summer_scheduled_fraction,
    m.winter_proxy_fraction,
    m.summer_proxy_fraction,
    m.stringency_mean,
    m.school_closing_mean
FROM case_province_month c
JOIN dim_province p ON c.adcode = p.adcode
LEFT JOIN cov_province_month m
    ON c.adcode = m.adcode AND c.year = m.year AND c.month = m.month
WHERE c.scope = 'province';

CREATE VIEW v_case_province_year_panel AS
SELECT
    cy.adcode,
    p.location,
    p.location_cn,
    p.region_code,
    cy.disease,
    d.disease_cn,
    cy.year,
    cy.source_month_rows,
    cy.strict_observed_months,
    cy.augmented_imputed_months,
    cy.cases_strict,
    cy.prior5_rate_strict_per_100k,
    cy.cases_augmented,
    cy.prior5_rate_augmented_per_100k,
    cy.annual_boundary_review,
    cov.population_year_end_persons,
    cov.population_average_10000,
    cov.population_status,
    cov.birth_rate_official_per_1000,
    cov.birth_rate_research_per_1000,
    cov.birth_rate_research_5y_per_1000,
    cov.national_mcv1_fraction,
    cov.national_dtpcv3_fraction,
    cov.urban_share_pct,
    cov.school_share_pct,
    cov.pig_stock_heads,
    cov.population_latitude_2010,
    cov.era5_temperature_mean_c,
    cov.era5_temperature_range_c,
    cov.era5_specific_humidity_range_gkg,
    cov.era5_precipitation_may_sep_mm,
    cov.era5_temperature_may_jun_c,
    cov.era5_threshold_20c_doy,
    cov.era5_threshold_20c_status,
    cov.stringency_mean,
    cov.school_closing_mean
FROM case_province_year cy
JOIN dim_province p ON cy.adcode = p.adcode
JOIN dim_disease d ON cy.disease = d.disease
LEFT JOIN cov_province_year cov
    ON cy.adcode = cov.adcode AND cy.year = cov.year;

CREATE VIEW v_case_national_age_strata AS
SELECT
    a.disease,
    d.disease_cn,
    a.year,
    a.age_group,
    a.age_group_order,
    g.age_lower,
    g.age_upper,
    a.cases,
    a.deaths,
    t.cases AS year_total_cases,
    CASE WHEN t.cases > 0 THEN CAST(a.cases AS REAL) / t.cases ELSE NULL END AS age_share_of_year,
    a.incidence_per_100k,
    a.mortality_per_100k,
    a.value_status,
    a.source_version
FROM case_national_age_year a
JOIN dim_disease d ON a.disease = d.disease
JOIN dim_age_group g ON a.age_group = g.age_group
JOIN case_national_age_year t
    ON a.disease = t.disease AND a.year = t.year AND t.age_group = 'all'
WHERE a.is_age_total = 0;

CREATE VIEW v_case_national_age_rates AS
SELECT
    a.disease,
    d.disease_cn,
    a.year,
    a.age_group,
    a.age_group_order,
    g.age_lower,
    g.age_upper,
    a.is_age_total,
    a.cases,
    a.deaths,
    w.pop_total_persons AS wpp_pop_persons,
    w.pop_share AS wpp_pop_share,
    CASE WHEN w.pop_total_persons > 0 THEN CAST(a.cases AS REAL) * 100000.0 / w.pop_total_persons ELSE NULL END AS wpp_incidence_per_100k,
    CASE WHEN w.pop_total_persons > 0 THEN CAST(a.deaths AS REAL) * 100000.0 / w.pop_total_persons ELSE NULL END AS wpp_mortality_per_100k,
    CASE WHEN a.cases > 0 THEN CAST(a.deaths AS REAL) * 100.0 / a.cases ELSE NULL END AS cfr_pct,
    a.incidence_per_100k AS phsdc_incidence_per_100k,
    a.value_status,
    a.source_version
FROM case_national_age_year a
JOIN dim_disease d ON a.disease = d.disease
JOIN dim_age_group g ON a.age_group = g.age_group
LEFT JOIN demography_wpp2024_surveillance_age w
    ON a.year = w.year AND a.age_group = w.age_group;
