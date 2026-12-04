package gen

import "testing"

func TestPascalName(t *testing.T) {
	for in, want := range map[string]string{"sprite": "Sprite", "msdf_text": "MsdfText", "ui-rect": "UiRect", "UI-rect": "UI_rect",
		"2d_sprite": "_2dSprite", "Quad": "Quad", "vs_main": "VsMain"} {
		if got := pascalName(in); got != want {
			t.Errorf("PascalName(%q) = %q, want %q", in, got, want)
		}
	}
}
