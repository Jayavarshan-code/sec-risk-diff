-- Each finding lists the individual changes the model claimed, with whether code could confirm
-- each one (a quote exists, and an "added" claim is really absent from the old text, and so on).
ALTER TABLE findings ADD COLUMN changes JSONB NOT NULL DEFAULT '[]'::jsonb;
