from django.urls import path

from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("categoria/<slug:slug>/", views.categoria, name="categoria"),
    path("metodo/<str:metodo_id>/", views.metodo, name="metodo"),
]
